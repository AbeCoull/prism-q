//! Exact defect-core variable elimination via min-fill ordering with treewidth cap
//! and log-scale tracking to prevent `f64` overflow or underflow.

use num_complex::Complex64;
use smallvec::SmallVec;

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);

/// Complex scalar stored as `val * exp(log_scale)` to avoid `f64` underflow or overflow.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScaledComplex {
    pub val: Complex64,
    pub log_scale: f64,
}

impl Default for ScaledComplex {
    fn default() -> Self {
        Self::ZERO
    }
}

impl ScaledComplex {
    pub const ZERO: Self = Self {
        val: ZERO,
        log_scale: f64::NEG_INFINITY,
    };

    pub const ONE: Self = Self {
        val: ONE,
        log_scale: 0.0,
    };

    #[inline]
    pub fn from_complex(val: Complex64) -> Self {
        let n = val.norm();
        if n == 0.0 || !n.is_finite() {
            Self::ZERO
        } else {
            Self {
                val: val / n,
                log_scale: n.ln(),
            }
        }
    }

    #[inline]
    pub fn from_val_and_log(val: Complex64, log_scale: f64) -> Self {
        let n = val.norm();
        if n == 0.0 || !n.is_finite() || !log_scale.is_finite() {
            Self::ZERO
        } else {
            Self {
                val: val / n,
                log_scale: log_scale + n.ln(),
            }
        }
    }

    #[inline]
    pub fn to_complex(self) -> Complex64 {
        if !self.log_scale.is_finite() {
            ZERO
        } else {
            self.val * self.log_scale.exp()
        }
    }

    #[inline]
    pub fn is_zero(self) -> bool {
        !self.log_scale.is_finite() || (self.val.re == 0.0 && self.val.im == 0.0)
    }

    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn mul(self, rhs: Self) -> Self {
        if self.is_zero() || rhs.is_zero() {
            Self::ZERO
        } else {
            Self::from_val_and_log(self.val * rhs.val, self.log_scale + rhs.log_scale)
        }
    }

    #[inline]
    pub fn mul_complex(self, c: Complex64) -> Self {
        self.mul(Self::from_complex(c))
    }

    #[inline]
    pub fn mul_exp(self, delta_log: Complex64) -> Self {
        if self.is_zero() {
            Self::ZERO
        } else {
            let phase = Complex64::new(delta_log.im.cos(), delta_log.im.sin());
            Self::from_val_and_log(self.val * phase, self.log_scale + delta_log.re)
        }
    }

    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn div(self, rhs: Self) -> Self {
        if self.is_zero() || rhs.is_zero() {
            Self::ZERO
        } else {
            Self::from_val_and_log(self.val / rhs.val, self.log_scale - rhs.log_scale)
        }
    }
}

/// Dense tensor factor over a sorted list of binary variables `vars`.
#[derive(Debug, Clone)]
pub(crate) struct BinaryFactor {
    pub vars: SmallVec<[usize; 16]>,
    pub data: Vec<Complex64>,
    pub log_scale: f64,
}

impl BinaryFactor {
    pub fn new(vars: SmallVec<[usize; 16]>, mut data: Vec<Complex64>) -> Self {
        debug_assert_eq!(data.len(), 1usize << vars.len());
        let mut max_abs = 0.0f64;
        for &z in &data {
            let a = z.norm();
            if a > max_abs {
                max_abs = a;
            }
        }
        let log_scale = if max_abs > 0.0 && max_abs.is_finite() {
            let inv = 1.0 / max_abs;
            for z in &mut data {
                *z *= inv;
            }
            max_abs.ln()
        } else {
            f64::NEG_INFINITY
        };
        Self {
            vars,
            data,
            log_scale,
        }
    }

    pub fn unary(var: usize, w0: Complex64, w1: Complex64) -> Self {
        let mut vars = SmallVec::new();
        vars.push(var);
        Self::new(vars, vec![w0, w1])
    }
}

#[derive(Debug, Clone)]
pub(crate) enum CoreElimResult {
    Exact {
        value: ScaledComplex,
        peak_tw: usize,
    },
    TreewidthExceeded {
        peak_tw: usize,
    },
}

#[derive(Debug, Default, Clone)]
pub(crate) struct CoreElimScratch {
    active: Vec<bool>,
    eliminated: Vec<bool>,
    in_elim_set: Vec<bool>,
    adj: Vec<Vec<usize>>,
    involved: Vec<usize>,
    merged_vars: SmallVec<[usize; 16]>,
    var_to_bit: Vec<i32>,
    stride_maps: Vec<SmallVec<[usize; 16]>>,
}

impl CoreElimScratch {
    fn prepare(&mut self, num_vars: usize, num_factors: usize) {
        self.active.clear();
        self.active.resize(num_factors, true);
        self.eliminated.clear();
        self.eliminated.resize(num_vars, false);
        self.in_elim_set.clear();
        self.in_elim_set.resize(num_vars, true);
        self.var_to_bit.clear();
        self.var_to_bit.resize(num_vars, -1);
        if self.adj.len() < num_vars {
            self.adj.resize_with(num_vars, Vec::new);
        }
        for row in self.adj.iter_mut().take(num_vars) {
            row.clear();
        }
    }
}

/// Contract all `num_vars` binary variables in `factors` using exact min-fill ordering,
/// capping maximum intermediate clique width at `tw_max`.
pub(crate) fn contract_exact_min_fill(
    num_vars: usize,
    mut factors: Vec<BinaryFactor>,
    tw_max: usize,
    scratch: &mut CoreElimScratch,
) -> CoreElimResult {
    if factors.is_empty() {
        let scale = (num_vars as f64) * std::f64::consts::LN_2;
        return CoreElimResult::Exact {
            value: ScaledComplex {
                val: ONE,
                log_scale: scale,
            },
            peak_tw: 0,
        };
    }

    for f in &factors {
        if !f.log_scale.is_finite() {
            return CoreElimResult::Exact {
                value: ScaledComplex::ZERO,
                peak_tw: 0,
            };
        }
    }

    scratch.prepare(num_vars, factors.len());
    let mut peak_tw = 0usize;

    let mut var_seen = vec![false; num_vars];
    for f in &factors {
        if f.vars.len() > tw_max + 1 {
            return CoreElimResult::TreewidthExceeded {
                peak_tw: f.vars.len() - 1,
            };
        }
        for &v in &f.vars {
            var_seen[v] = true;
        }
        for i in 0..f.vars.len() {
            for j in (i + 1)..f.vars.len() {
                let u = f.vars[i];
                let v = f.vars[j];
                scratch.adj[u].push(v);
                scratch.adj[v].push(u);
            }
        }
    }
    for v in 0..num_vars {
        scratch.adj[v].sort_unstable();
        scratch.adj[v].dedup();
    }

    let mut extra_log_scale = 0.0f64;
    let mut remaining = 0usize;
    for (v, &seen) in var_seen.iter().enumerate().take(num_vars) {
        if !seen {
            scratch.eliminated[v] = true;
            extra_log_scale += std::f64::consts::LN_2;
        } else {
            remaining += 1;
        }
    }

    while remaining > 0 {
        let mut best_var = usize::MAX;
        let mut best_fill = usize::MAX;
        let mut best_deg = usize::MAX;

        for v in 0..num_vars {
            if scratch.eliminated[v] {
                continue;
            }
            let nbrs = &scratch.adj[v];
            let deg = nbrs.len();
            if deg == 0 {
                best_var = v;
                best_deg = 0;
                break;
            }
            let mut fill = 0usize;
            for i in 0..deg {
                let u = nbrs[i];
                let u_adj = &scratch.adj[u];
                for &w in &nbrs[(i + 1)..deg] {
                    if u_adj.binary_search(&w).is_err() {
                        fill += 1;
                    }
                }
            }
            if (fill, deg, v) < (best_fill, best_deg, best_var) {
                best_var = v;
                best_fill = fill;
                best_deg = deg;
            }
        }

        if best_deg > tw_max {
            return CoreElimResult::TreewidthExceeded { peak_tw: best_deg };
        }
        if best_deg > peak_tw {
            peak_tw = best_deg;
        }

        scratch.involved.clear();
        scratch.merged_vars.clear();
        for (fi, f) in factors.iter().enumerate() {
            if scratch.active[fi] && f.vars.contains(&best_var) {
                scratch.involved.push(fi);
                for &u in &f.vars {
                    if u != best_var && !scratch.merged_vars.contains(&u) {
                        scratch.merged_vars.push(u);
                    }
                }
            }
        }
        scratch.merged_vars.sort_unstable();
        let out_arity = scratch.merged_vars.len();
        if out_arity > tw_max {
            return CoreElimResult::TreewidthExceeded { peak_tw: out_arity };
        }
        if out_arity > peak_tw {
            peak_tw = out_arity;
        }

        for (bit, &u) in scratch.merged_vars.iter().enumerate() {
            scratch.var_to_bit[u] = bit as i32;
        }
        scratch.var_to_bit[best_var] = out_arity as i32;

        scratch.stride_maps.clear();
        let mut combined_log = 0.0f64;
        for &fi in &scratch.involved {
            combined_log += factors[fi].log_scale;
            let mut map = SmallVec::<[usize; 16]>::new();
            for &u in &factors[fi].vars {
                map.push(scratch.var_to_bit[u] as usize);
            }
            scratch.stride_maps.push(map);
        }

        let out_size = 1usize << out_arity;
        let mut out_data = vec![ZERO; out_size];
        let mut max_abs = 0.0f64;

        for (out_mask, out_slot) in out_data.iter_mut().enumerate().take(out_size) {
            let mut sum = ZERO;
            for v_bit in 0..2usize {
                let full_mask = out_mask | (v_bit << out_arity);
                let mut prod = ONE;
                for (k, &fi) in scratch.involved.iter().enumerate() {
                    let map = &scratch.stride_maps[k];
                    let mut local_idx = 0usize;
                    for (local_bit, &src_bit) in map.iter().enumerate() {
                        local_idx |= ((full_mask >> src_bit) & 1) << local_bit;
                    }
                    prod *= factors[fi].data[local_idx];
                    if prod == ZERO {
                        break;
                    }
                }
                sum += prod;
            }
            *out_slot = sum;
            let a = sum.norm();
            if a > max_abs {
                max_abs = a;
            }
        }

        for &u in &scratch.merged_vars {
            scratch.var_to_bit[u] = -1;
        }
        scratch.var_to_bit[best_var] = -1;

        for &fi in &scratch.involved {
            scratch.active[fi] = false;
        }

        let out_log = if max_abs > 0.0 && max_abs.is_finite() {
            let inv = 1.0 / max_abs;
            for z in &mut out_data {
                *z *= inv;
            }
            combined_log + max_abs.ln()
        } else {
            return CoreElimResult::Exact {
                value: ScaledComplex::ZERO,
                peak_tw,
            };
        };

        factors.push(BinaryFactor {
            vars: scratch.merged_vars.clone(),
            data: out_data,
            log_scale: out_log,
        });
        scratch.active.push(true);

        scratch.eliminated[best_var] = true;
        remaining -= 1;
        let nbrs = std::mem::take(&mut scratch.adj[best_var]);
        for &u in &nbrs {
            if let Ok(pos) = scratch.adj[u].binary_search(&best_var) {
                scratch.adj[u].remove(pos);
            }
        }
        for i in 0..nbrs.len() {
            let u = nbrs[i];
            for &w in &nbrs[(i + 1)..nbrs.len()] {
                if let Err(pos) = scratch.adj[u].binary_search(&w) {
                    scratch.adj[u].insert(pos, w);
                }
                if let Err(pos) = scratch.adj[w].binary_search(&u) {
                    scratch.adj[w].insert(pos, u);
                }
            }
        }
    }

    let mut total = ScaledComplex {
        val: ONE,
        log_scale: extra_log_scale,
    };
    for (fi, f) in factors.iter().enumerate() {
        if scratch.active[fi] {
            debug_assert!(f.vars.is_empty());
            total = total.mul(ScaledComplex {
                val: f.data[0],
                log_scale: f.log_scale,
            });
        }
    }

    CoreElimResult::Exact {
        value: total,
        peak_tw,
    }
}
