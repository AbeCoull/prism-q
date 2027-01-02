//! Environment contractions over the MPS chain: overlaps, Pauli expectations, and
//! the left and right environments the reductions read.

use num_complex::Complex64;

use super::{MpsBackend, ONE, ZERO};
use crate::backend::gemm::{gemm_nh, gemm_nn, gemm_tn};
use crate::error::Result;
use crate::pauli::{PauliAxis, PauliTerm};
#[cfg(feature = "parallel")]
use crate::rng::splitmix64;

/// Largest `bond_left * bond_right` at which a single-site environment step keeps
/// the four-index sum and its zero skip rather than two dense passes.
const DENSE_ENV_MAX_BONDS: usize = 4;

/// Pauli axis for [`MpsBackend::pauli_expectation`]. Identity factors
/// are conveyed by omission from the factor list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MpsPauliAxis {
    X,
    Y,
    Z,
}

pub(super) fn mps_pauli_factors(observable: &[PauliTerm]) -> Vec<(usize, MpsPauliAxis)> {
    observable
        .iter()
        .map(|term| {
            let axis = match term.axis {
                PauliAxis::X => MpsPauliAxis::X,
                PauliAxis::Y => MpsPauliAxis::Y,
                PauliAxis::Z => MpsPauliAxis::Z,
            };
            (term.qubit, axis)
        })
        .collect()
}

/// Replace each `[j, α']` pair of rows in `tmp`, laid out `[β, j, α']` with
/// rows of `br`, by `Σ_j tmp[β, j, α'] · M[j, k]` for the Pauli matrix `M`.
fn fold_pauli_into_rows(tmp: &mut [Complex64], br: usize, axis: Option<MpsPauliAxis>) {
    let Some(axis) = axis else {
        return;
    };
    for pair in tmp.chunks_exact_mut(2 * br) {
        let (zero, one) = pair.split_at_mut(br);
        match axis {
            MpsPauliAxis::X => zero.swap_with_slice(one),
            MpsPauliAxis::Y => {
                for (z, o) in zero.iter_mut().zip(one) {
                    let (z0, o0) = (*z, *o);
                    *z = Complex64::new(-o0.im, o0.re);
                    *o = Complex64::new(z0.im, -z0.re);
                }
            }
            MpsPauliAxis::Z => {
                for o in one {
                    *o = -*o;
                }
            }
        }
    }
}

/// `Σ tmp'[β, k, α'] · cap[β, k, α']` over two `[β, j, α']` buffers with rows of
/// `br`, where `tmp'` is `tmp` with the Pauli matrix folded in as
/// [`fold_pauli_into_rows`] folds it.
fn pauli_dot(
    tmp: &[Complex64],
    cap: &[Complex64],
    br: usize,
    axis: Option<MpsPauliAxis>,
) -> Complex64 {
    let dot = |x: &[Complex64], y: &[Complex64]| -> Complex64 {
        x.iter().zip(y).map(|(&a, &b)| a * b).sum()
    };
    let mut value = ZERO;
    for (t, c) in tmp.chunks_exact(2 * br).zip(cap.chunks_exact(2 * br)) {
        let (t0, t1) = t.split_at(br);
        let (c0, c1) = c.split_at(br);
        value += match axis {
            None => dot(t0, c0) + dot(t1, c1),
            Some(MpsPauliAxis::X) => dot(t1, c0) + dot(t0, c1),
            Some(MpsPauliAxis::Y) => Complex64::i() * (dot(t1, c0) - dot(t0, c1)),
            Some(MpsPauliAxis::Z) => dot(t0, c0) - dot(t1, c1),
        };
    }
    value
}

fn identity_env(dim: usize) -> Vec<Complex64> {
    let mut env = vec![ZERO; dim * dim];
    for i in 0..dim {
        env[i * dim + i] = ONE;
    }
    env
}

/// Whether [`density_samples`] finds no zero in the site tensor `y`.
#[cfg(feature = "parallel")]
pub(super) fn looks_dense(y: &[Complex64]) -> bool {
    density_samples(y.len()).all(|at| y[at] != ZERO)
}

/// Indices below `len`, one at a hashed place in each of 64 equal parts, so they are
/// distinct from 64 entries up. At a fixed stride they can all fall on one diagonal or
/// block of a sparse site.
#[cfg(feature = "parallel")]
pub(super) fn density_samples(len: usize) -> impl Iterator<Item = usize> {
    (0..64).map(move |t| {
        let (start, end) = (t * len / 64, (t + 1) * len / 64);
        let fraction = splitmix64(t as u64) >> 32;
        start + ((fraction * (end - start) as u64) >> 32) as usize
    })
}

/// Contract an overlap step `out = xᵀ · y`, with `y` the `r × n` site tensor, `x` of
/// `r × m` and `out` of `m × n` zeros on entry. Sites that pass [`looks_dense`] go
/// through faer.
fn overlap_step<const CONJ_Y: bool>(
    out: &mut [Complex64],
    x: &[Complex64],
    y: &[Complex64],
    m: usize,
    n: usize,
) {
    #[cfg(feature = "parallel")]
    {
        use crate::backend::gemm::{MIN_FAER_GEMM_WORK, MIN_FAER_SEQ_GEMM_WORK, gemm_tn_seq};
        let work = m * y.len();
        if work >= MIN_FAER_SEQ_GEMM_WORK && looks_dense(y) {
            let r = y.len() / n;
            if work >= MIN_FAER_GEMM_WORK {
                gemm_tn::<CONJ_Y>(out, x, y, r, m, n);
            } else {
                gemm_tn_seq::<CONJ_Y>(out, x, y, r, m, n);
            }
            return;
        }
    }
    overlap_step_skip_zeros::<CONJ_Y>(out, x, y, m, n);
}

/// [`overlap_step`] over the nonzero entries of `y`, which faer cannot skip. Sites that
/// conserve one charge are about 0.30 nonzero at bond 16 and 0.23 at 128, sites with two
/// charges 0.12 and 0.09.
// Out of line, because the loop compiled up to 1.3 times slower inside the sweep.
#[inline(never)]
fn overlap_step_skip_zeros<const CONJ_Y: bool>(
    out: &mut [Complex64],
    x: &[Complex64],
    y: &[Complex64],
    m: usize,
    n: usize,
) {
    for i in 0..y.len() / n {
        for k in 0..n {
            let y_ik = if CONJ_Y {
                y[i * n + k].conj()
            } else {
                y[i * n + k]
            };
            if y_ik == ZERO {
                continue;
            }
            for j in 0..m {
                out[j * n + k] += y_ik * x[i * m + j];
            }
        }
    }
}

impl MpsBackend {
    /// `<self|other>` for two chains with the same site layout; an error when
    /// the qubit counts or layouts differ.
    ///
    /// Contracts left-to-right through the environment tensor in two passes
    /// per site, `O(n χ³)` against the naive four-index sum.
    pub fn inner_product(&self, other: &Self) -> Result<Complex64> {
        self.inner_product_with_scratch(other, &mut Vec::new(), &mut Vec::new())
    }

    /// [`Self::inner_product`] with caller-owned scratch. `tmp` and
    /// `next_env` are cleared and resized per site, so a caller evaluating
    /// many overlaps pays one small environment allocation per call instead
    /// of two per site.
    pub(crate) fn inner_product_with_scratch(
        &self,
        other: &Self,
        tmp: &mut Vec<Complex64>,
        next_env: &mut Vec<Complex64>,
    ) -> Result<Complex64> {
        if self.num_qubits != other.num_qubits {
            return Err(crate::error::PrismError::InvalidParameter {
                message: format!(
                    "MPS inner product requires equal qubit counts; got {} vs {}",
                    self.num_qubits, other.num_qubits,
                ),
            });
        }
        if self.logical_to_site != other.logical_to_site {
            return Err(crate::error::PrismError::InvalidParameter {
                message: "MPS inner product requires identical logical_to_site permutations"
                    .to_string(),
            });
        }
        if self.num_qubits == 0 {
            return Ok(ONE);
        }

        let mut env: Vec<Complex64> = vec![ONE; 1];

        for i in 0..self.num_qubits {
            let a = &self.sites[i];
            let b = &other.sites[i];
            let br_a = a.bond_right;
            let bl_b = b.bond_left;
            let br_b = b.bond_right;

            // Step 1: tmp[β, j, α'] = Σ_α env[α, β] · conj(A[α, j, α'])
            tmp.clear();
            tmp.resize(bl_b * 2 * br_a, ZERO);
            overlap_step::<true>(tmp, &env, &a.data, bl_b, 2 * br_a);

            // Step 2: next_env[α', β'] = Σ_{β, j} tmp[β, j, α'] · B[β, j, β']
            next_env.clear();
            next_env.resize(br_a * br_b, ZERO);
            overlap_step::<false>(next_env, tmp, &b.data, br_a, br_b);

            std::mem::swap(&mut env, next_env);
        }

        Ok(env[0])
    }

    /// `⟨ψ|P|ψ⟩` for the Pauli string with one factor per listed
    /// `(qubit, axis)`, identity elsewhere. Walks the contraction once
    /// (`O(N·χ³)`) and applies each site's Pauli matrix inline, with no MPS
    /// clone and no gate apply pass.
    /// Duplicate factors on the same qubit are rejected.
    pub(crate) fn pauli_expectation(
        &self,
        pauli_factors: &[(usize, MpsPauliAxis)],
    ) -> Result<Complex64> {
        if self.num_qubits == 0 {
            return Ok(ONE);
        }

        let site_axis = self.pauli_site_axes(pauli_factors)?;

        if let Some(center) = self.center {
            let Some(first) = site_axis.iter().position(Option::is_some) else {
                let norm: f64 = self.sites[center]
                    .data
                    .iter()
                    .map(Complex64::norm_sqr)
                    .sum();
                return Ok(Complex64::new(norm, 0.0));
            };
            let last = site_axis.iter().rposition(Option::is_some).unwrap();
            let from = first.min(center);
            let to = last.max(center);
            let mut env = identity_env(self.sites[from].bond_left);
            let mut next = Vec::new();
            let mut tmp = Vec::new();
            for (site, &axis) in site_axis.iter().enumerate().take(to + 1).skip(from) {
                self.contract_pauli_env(site, &env, axis, &mut tmp, &mut next);
                std::mem::swap(&mut env, &mut next);
            }
            let br = self.sites[to].bond_right;
            let mut trace = ZERO;
            for i in 0..br {
                trace += env[i * br + i];
            }
            return Ok(trace);
        }

        let mut env: Vec<Complex64> = vec![ONE; 1];
        let mut next = Vec::new();
        let mut tmp = Vec::new();
        for (site, &axis) in site_axis.iter().enumerate() {
            self.contract_pauli_env(site, &env, axis, &mut tmp, &mut next);
            std::mem::swap(&mut env, &mut next);
        }

        Ok(env[0])
    }

    /// Site index of each requested Pauli factor, `None` where the string acts
    /// as identity. Rejects out-of-range qubits and duplicate factors.
    pub(super) fn pauli_site_axes(
        &self,
        pauli_factors: &[(usize, MpsPauliAxis)],
    ) -> Result<Vec<Option<MpsPauliAxis>>> {
        let mut site_axis: Vec<Option<MpsPauliAxis>> = vec![None; self.num_qubits];
        for &(qubit, axis) in pauli_factors {
            if qubit >= self.num_qubits {
                return Err(crate::error::PrismError::InvalidParameter {
                    message: format!(
                        "MPS Pauli expectation: qubit {qubit} out of range (n={})",
                        self.num_qubits
                    ),
                });
            }
            let site = self.logical_to_site[qubit];
            if site_axis[site].is_some() {
                return Err(crate::error::PrismError::InvalidParameter {
                    message: format!("MPS Pauli expectation: duplicate factor on qubit {qubit}"),
                });
            }
            site_axis[site] = Some(axis);
        }
        Ok(site_axis)
    }

    /// Absorb one site into the `⟨ψ|P|ψ⟩` environment, applying `axis` as the
    /// site's Pauli matrix (identity when `None`), as two matrix products.
    ///
    /// `env` is the `bond_left` square indexed `[bra bond, ket bond]`; `out`
    /// is resized to the `bond_right` square indexed the same way. `tmp` is
    /// scratch held across a sweep, and on return holds the first product
    /// with the Pauli matrix folded in.
    pub(super) fn contract_pauli_env(
        &self,
        site: usize,
        env: &[Complex64],
        axis: Option<MpsPauliAxis>,
        tmp: &mut Vec<Complex64>,
        out: &mut Vec<Complex64>,
    ) {
        self.pauli_env_bra_half(site, env, tmp);
        fold_pauli_into_rows(tmp, self.sites[site].bond_right, axis);
        self.pauli_env_ket_half(site, tmp, out);
    }

    /// `tmp[β, j, α'] = Σ_α env[α, β] · conj(A[α, j, α'])`, the first product of
    /// [`Self::contract_pauli_env`], before any Pauli matrix.
    fn pauli_env_bra_half(&self, site: usize, env: &[Complex64], tmp: &mut Vec<Complex64>) {
        let a = &self.sites[site];
        let bl = a.bond_left;
        let br = a.bond_right;
        debug_assert_eq!(env.len(), bl * bl);
        tmp.resize(bl * 2 * br, ZERO);
        gemm_tn::<true>(tmp, env, &a.data, bl, bl, 2 * br);
    }

    /// `out[α', β'] = Σ_{β, k} tmp[β, k, α'] · A[β, k, β']`, the second product of
    /// [`Self::contract_pauli_env`].
    fn pauli_env_ket_half(&self, site: usize, tmp: &[Complex64], out: &mut Vec<Complex64>) {
        let a = &self.sites[site];
        let bl = a.bond_left;
        let br = a.bond_right;
        out.resize(br * br, ZERO);
        gemm_tn::<false>(out, tmp, &a.data, 2 * bl, br, br);
    }

    /// `⟨ψ|P|ψ⟩ / ⟨ψ|ψ⟩` for each observable from one sweep in each direction.
    ///
    /// Each sweep keeps the first product of its step: the forward sweep's
    /// `conj(A)` against the left environment where a window opens, and the
    /// backward sweep's `A` against the right environment where windows close.
    /// A window runs the ket half of the step at its first site, full steps over
    /// its interior and the bra half at its last site, then closes as the
    /// elementwise product of the two kept products with the Pauli matrix folded
    /// in, `O(χ²)` against `O(χ³)` for a step, so a single-site observable takes
    /// no step.
    /// The kept products hold `2·bl·br` entries per opening site, never more
    /// than the `bl² + br²` of the two environments a window would otherwise
    /// read.
    pub(super) fn windowed_pauli_expectations(
        &self,
        observables: &[Vec<PauliTerm>],
    ) -> Result<Vec<f64>> {
        struct Window {
            index: usize,
            first: usize,
            last: usize,
            axes: Vec<Option<MpsPauliAxis>>,
        }

        let n = self.num_qubits;
        let mut windows = Vec::with_capacity(observables.len());
        let mut opens = vec![false; n];
        for (index, observable) in observables.iter().enumerate() {
            let site_axis = self.pauli_site_axes(&mps_pauli_factors(observable))?;
            let Some(first) = site_axis.iter().position(Option::is_some) else {
                continue;
            };
            let last = site_axis.iter().rposition(Option::is_some).unwrap();
            opens[first] = true;
            windows.push(Window {
                index,
                first,
                last,
                axes: site_axis[first..=last].to_vec(),
            });
        }

        let mut values = vec![1.0; observables.len()];
        if let Some(center) = self.center {
            let norm: f64 = self.sites[center]
                .data
                .iter()
                .map(Complex64::norm_sqr)
                .sum();
            if norm == 0.0 {
                return Ok(vec![0.0; observables.len()]);
            }
            if windows.is_empty() {
                return Ok(values);
            }

            let max_first = windows.iter().map(|w| w.first).max().unwrap();
            let mut opened: Vec<Vec<Complex64>> = vec![Vec::new(); n];
            for (site, slot) in opened.iter_mut().enumerate().take(center + 1) {
                if opens[site] {
                    *slot = self.sites[site].data.iter().map(Complex64::conj).collect();
                }
            }
            let mut env = Vec::new();
            let mut next = Vec::new();
            let mut tmp = Vec::new();
            if max_first > center {
                env = identity_env(self.sites[center].bond_left);
                for site in center..max_first {
                    self.contract_pauli_env(site, &env, None, &mut tmp, &mut next);
                    std::mem::swap(&mut env, &mut next);
                    if site > center && opens[site] {
                        opened[site] = std::mem::take(&mut tmp);
                    }
                }
                self.pauli_env_bra_half(max_first, &env, &mut tmp);
                opened[max_first] = std::mem::take(&mut tmp);
            }

            windows.sort_unstable_by_key(|w| std::cmp::Reverse(w.last));
            let mut pending = windows.iter().peekable();
            while let Some(w) = pending.next_if(|w| w.last >= center) {
                let site = w.last;
                let br = self.sites[site].bond_right;
                let close_axis = w.axes[w.axes.len() - 1];
                let closing_slice = &self.sites[site].data;
                let value = if w.first == site {
                    pauli_dot(&opened[site], closing_slice, br, close_axis)
                } else {
                    tmp.clear();
                    tmp.extend_from_slice(&opened[w.first]);
                    fold_pauli_into_rows(&mut tmp, self.sites[w.first].bond_right, w.axes[0]);
                    self.pauli_env_ket_half(w.first, &tmp, &mut env);
                    for (s, &axis) in (w.first + 1..site).zip(&w.axes[1..w.axes.len() - 1]) {
                        self.contract_pauli_env(s, &env, axis, &mut tmp, &mut next);
                        std::mem::swap(&mut env, &mut next);
                    }
                    self.pauli_env_bra_half(site, &env, &mut tmp);
                    pauli_dot(&tmp, closing_slice, br, close_axis)
                };
                values[w.index] = value.re / norm;
            }

            if pending.peek().is_some() {
                let stop = windows.last().unwrap().last;
                let mut right = identity_env(self.sites[center].bond_right);
                let mut right_next = Vec::new();
                let mut closing = Vec::new();
                self.contract_right_env(center, &right, &mut closing, &mut right_next);
                std::mem::swap(&mut right, &mut right_next);
                for site in (stop..center).rev() {
                    if site > stop {
                        self.contract_right_env(site, &right, &mut closing, &mut right_next);
                        std::mem::swap(&mut right, &mut right_next);
                    } else {
                        self.pauli_env_right_half(site, &right, &mut closing);
                    }
                    let br = self.sites[site].bond_right;
                    while let Some(w) = pending.next_if(|w| w.last == site) {
                        let close_axis = w.axes[w.axes.len() - 1];
                        let value = if w.first == site {
                            pauli_dot(&opened[site], &closing, br, close_axis)
                        } else {
                            tmp.clear();
                            tmp.extend_from_slice(&opened[w.first]);
                            fold_pauli_into_rows(
                                &mut tmp,
                                self.sites[w.first].bond_right,
                                w.axes[0],
                            );
                            self.pauli_env_ket_half(w.first, &tmp, &mut env);
                            for (s, &axis) in (w.first + 1..site).zip(&w.axes[1..w.axes.len() - 1])
                            {
                                self.contract_pauli_env(s, &env, axis, &mut tmp, &mut next);
                                std::mem::swap(&mut env, &mut next);
                            }
                            self.pauli_env_bra_half(site, &env, &mut tmp);
                            pauli_dot(&tmp, &closing, br, close_axis)
                        };
                        values[w.index] = value.re / norm;
                    }
                }
            }
            return Ok(values);
        }

        let mut opened: Vec<Vec<Complex64>> = vec![Vec::new(); n];
        let mut env = vec![ONE; 1];
        let mut next = Vec::new();
        let mut tmp = Vec::new();
        for site in 0..n {
            self.contract_pauli_env(site, &env, None, &mut tmp, &mut next);
            std::mem::swap(&mut env, &mut next);
            if opens[site] {
                opened[site] = std::mem::take(&mut tmp);
            }
        }
        let norm = env[0].re;
        if norm == 0.0 {
            return Ok(vec![0.0; observables.len()]);
        }

        windows.sort_unstable_by_key(|w| std::cmp::Reverse(w.last));
        let Some(stop) = windows.last().map(|w| w.last) else {
            return Ok(values);
        };
        let mut pending = windows.iter().peekable();
        let mut right = vec![ONE; 1];
        let mut right_next = Vec::new();
        let mut closing = Vec::new();
        for site in (stop..n).rev() {
            if site > stop {
                self.contract_right_env(site, &right, &mut closing, &mut right_next);
                std::mem::swap(&mut right, &mut right_next);
            } else {
                self.pauli_env_right_half(site, &right, &mut closing);
            }
            let br = self.sites[site].bond_right;
            while let Some(w) = pending.next_if(|w| w.last == site) {
                let close_axis = w.axes[w.axes.len() - 1];
                let value = if w.first == site {
                    pauli_dot(&opened[site], &closing, br, close_axis)
                } else {
                    tmp.clear();
                    tmp.extend_from_slice(&opened[w.first]);
                    fold_pauli_into_rows(&mut tmp, self.sites[w.first].bond_right, w.axes[0]);
                    self.pauli_env_ket_half(w.first, &tmp, &mut env);
                    for (s, &axis) in (w.first + 1..site).zip(&w.axes[1..w.axes.len() - 1]) {
                        self.contract_pauli_env(s, &env, axis, &mut tmp, &mut next);
                        std::mem::swap(&mut env, &mut next);
                    }
                    self.pauli_env_bra_half(site, &env, &mut tmp);
                    pauli_dot(&tmp, &closing, br, close_axis)
                };
                values[w.index] = value.re / norm;
            }
        }
        Ok(values)
    }

    /// Identity environments left of every site, plus `⟨ψ|ψ⟩` as the last
    /// entry, in the `[bra bond, ket bond]` convention of
    /// [`MpsBackend::contract_pauli_env`].
    ///
    /// Entry `s` is the contraction of sites `0..s`, so it has `bond_left(s)`
    /// columns and entry `num_qubits` is the `1x1` norm.
    pub(super) fn pauli_env_prefixes(&self) -> Vec<Vec<Complex64>> {
        let mut prefixes = Vec::with_capacity(self.num_qubits + 1);
        prefixes.push(vec![ONE; 1]);
        let mut tmp = Vec::new();
        for site in 0..self.num_qubits {
            let mut next = Vec::new();
            self.contract_pauli_env(site, prefixes.last().unwrap(), None, &mut tmp, &mut next);
            prefixes.push(next);
        }
        prefixes
    }

    /// Left environment of `site`, contracted from `from`; every site before
    /// `from` must be a left isometry, so the sweep starts there at identity.
    pub(super) fn compute_left_env(&self, from: usize, site: usize) -> Vec<Complex64> {
        let mut env_dim = self.sites[from].bond_left;
        let mut env = identity_env(env_dim);
        let mut tmp = Vec::new();

        for s in from..site {
            let t = &self.sites[s];
            let bl = t.bond_left;
            let br = t.bond_right;
            debug_assert_eq!(env_dim, bl);

            if bl * br > DENSE_ENV_MAX_BONDS {
                env = self.contract_left_env(s, &env, &mut tmp);
                env_dim = br;
                continue;
            }

            let mut new_env = vec![ZERO; br * br];
            for gamma in 0..br {
                for gamma_p in 0..br {
                    let mut val = ZERO;
                    for alpha in 0..bl {
                        for alpha_p in 0..bl {
                            let env_val = env[alpha * bl + alpha_p];
                            if env_val == ZERO {
                                continue;
                            }
                            for i in 0..2 {
                                val += env_val
                                    * t.data[t.idx(alpha, i, gamma)]
                                    * t.data[t.idx(alpha_p, i, gamma_p)].conj();
                            }
                        }
                    }
                    new_env[gamma * br + gamma_p] = val;
                }
            }
            env = new_env;
            env_dim = br;
        }
        env
    }

    /// Absorb one site into a left environment, the mirror of
    /// [`Self::contract_right_env`].
    fn contract_left_env(
        &self,
        site: usize,
        env: &[Complex64],
        tmp: &mut Vec<Complex64>,
    ) -> Vec<Complex64> {
        let t = &self.sites[site];
        let bl = t.bond_left;
        let br = t.bond_right;

        // tmp[α', i, γ] = Σ_α env[α, α'] · A[α, i, γ]
        tmp.clear();
        tmp.resize(bl * 2 * br, ZERO);
        for alpha in 0..bl {
            for alpha_p in 0..bl {
                let e = env[alpha * bl + alpha_p];
                if e == ZERO {
                    continue;
                }
                for i in 0..2 {
                    let src = t.idx(alpha, i, 0);
                    let dst = (alpha_p * 2 + i) * br;
                    for gamma in 0..br {
                        tmp[dst + gamma] += e * t.data[src + gamma];
                    }
                }
            }
        }

        // new_env[γ, γ'] = Σ_{α', i} tmp[α', i, γ] · conj(A[α', i, γ'])
        let mut new_env = vec![ZERO; br * br];
        for alpha_p in 0..bl {
            for i in 0..2 {
                let row = (alpha_p * 2 + i) * br;
                let src = t.idx(alpha_p, i, 0);
                for gamma in 0..br {
                    let x = tmp[row + gamma];
                    if x == ZERO {
                        continue;
                    }
                    for gamma_p in 0..br {
                        new_env[gamma * br + gamma_p] += x * t.data[src + gamma_p].conj();
                    }
                }
            }
        }
        new_env
    }

    /// Absorb one site into a right environment as two matrix products:
    /// `O(χ³)` instead of the four-index sum's `O(χ⁴)`. `out` is resized to the
    /// `bond_left` square, and `tmp` carries the intermediate across a sweep so
    /// the inner buffer is allocated once rather than per site. On return `tmp`
    /// holds `A[α, i, β] · env[β, β']`, laid out `[α, i, β']`.
    ///
    /// [`Self::compute_right_env`] calls this only past
    /// [`DENSE_ENV_MAX_BONDS`]. Below it the chains a projection leaves behind
    /// carry zeros, and the four-index form's `env_val == ZERO` skip beat dense
    /// `O(χ³)` arithmetic by 14% on `mps/hotspots/measure_reset_32q_r3` (496 µs
    /// against 574 µs) while that row still went through the environments.
    /// First product of [`Self::contract_right_env`]: `tmp[α, i, β'] = Σ_β A[α, i, β] · env[β, β']`.
    fn pauli_env_right_half(&self, site: usize, env: &[Complex64], tmp: &mut Vec<Complex64>) {
        let t = &self.sites[site];
        let bl = t.bond_left;
        let br = t.bond_right;
        debug_assert_eq!(env.len(), br * br);
        tmp.resize(bl * 2 * br, ZERO);
        gemm_nn(tmp, &t.data, env, 2 * bl, br, br);
    }

    pub(super) fn contract_right_env(
        &self,
        site: usize,
        env: &[Complex64],
        tmp: &mut Vec<Complex64>,
        out: &mut Vec<Complex64>,
    ) {
        let t = &self.sites[site];
        let bl = t.bond_left;
        let br = t.bond_right;
        debug_assert_eq!(env.len(), br * br);

        // tmp[α, i, β'] = Σ_β A[α, i, β] · env[β, β']
        tmp.resize(bl * 2 * br, ZERO);
        gemm_nn(tmp, &t.data, env, 2 * bl, br, br);

        // out[α, α'] = Σ_{i, β'} tmp[α, i, β'] · conj(A[α', i, β'])
        out.resize(bl * bl, ZERO);
        gemm_nh(out, tmp, &t.data, bl, 2 * br, bl);
    }

    /// Right environment of `site`, contracted from `to`; every site after `to`
    /// must be a right isometry, so the sweep starts there at identity.
    pub(super) fn compute_right_env(&self, site: usize, to: usize) -> Vec<Complex64> {
        let mut env_dim = self.sites[to].bond_right;
        let mut env = identity_env(env_dim);
        let mut tmp = Vec::new();
        let mut next = Vec::new();

        for s in (site + 1..=to).rev() {
            let t = &self.sites[s];
            let bl = t.bond_left;
            let br = t.bond_right;
            debug_assert_eq!(env_dim, br);

            if bl * br > DENSE_ENV_MAX_BONDS {
                self.contract_right_env(s, &env, &mut tmp, &mut next);
                std::mem::swap(&mut env, &mut next);
                env_dim = bl;
                continue;
            }

            let mut new_env = vec![ZERO; bl * bl];
            for alpha in 0..bl {
                for alpha_p in 0..bl {
                    let mut val = ZERO;
                    for beta in 0..br {
                        for beta_p in 0..br {
                            let env_val = env[beta * br + beta_p];
                            if env_val == ZERO {
                                continue;
                            }
                            for i in 0..2 {
                                val += t.data[t.idx(alpha, i, beta)]
                                    * t.data[t.idx(alpha_p, i, beta_p)].conj()
                                    * env_val;
                            }
                        }
                    }
                    new_env[alpha * bl + alpha_p] = val;
                }
            }
            env = new_env;
            env_dim = bl;
        }
        env
    }

    #[cfg(feature = "parallel")]
    pub(super) fn env_uses_faer(&self) -> bool {
        self.sites.iter().any(|s| {
            2 * s.bond_left * s.bond_right * s.bond_left.max(s.bond_right)
                >= crate::backend::gemm::MIN_FAER_GEMM_WORK
        })
    }

    /// Right environment of every site, in one backward sweep.
    ///
    /// `envs[s]` is what [`Self::compute_right_env`] returns for `s`, but the
    /// sweep shares each partial contraction with the site to its left, so all
    /// `n` cost one pass instead of `n`.
    #[cfg(test)]
    pub(super) fn right_environments(&self) -> Vec<Vec<Complex64>> {
        let n = self.num_qubits;
        let mut envs: Vec<Vec<Complex64>> = Vec::with_capacity(n);
        let mut tmp = Vec::new();
        envs.push(vec![ONE]);
        for site in (1..n).rev() {
            let mut next = Vec::new();
            self.contract_right_env(site, envs.last().unwrap(), &mut tmp, &mut next);
            envs.push(next);
        }
        envs.reverse();
        envs
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::Backend;
    use crate::circuit::Circuit;
    use crate::gates::Gate;
    use crate::pauli::PauliTerm;

    fn sample_mps_chain(n: usize) -> MpsBackend {
        let mut c = Circuit::new(n, 0);
        for layer in 0..3 {
            for q in 0..n {
                c.add_gate(Gate::Ry(0.27 * (q + 1) as f64 + 0.19 * layer as f64), &[q]);
                c.add_gate(Gate::Rz(0.13 * (q + 1) as f64 - 0.11 * layer as f64), &[q]);
            }
            for q in (layer % 2..n - 1).step_by(2) {
                c.add_gate(Gate::Cx, &[q, q + 1]);
            }
        }
        let mut mps = MpsBackend::new(42, 64);
        mps.init(n, 0).unwrap();
        mps.apply_instructions(&c.instructions).unwrap();
        mps
    }

    #[test]
    fn center_fast_paths_match_full_sweep_expectations() {
        let n = 10;
        let base = sample_mps_chain(n);
        let observables = vec![
            vec![],
            vec![PauliTerm::z(0)],
            vec![PauliTerm::x(4)],
            vec![PauliTerm::y(9)],
            vec![PauliTerm::x(0), PauliTerm::z(2)],
            vec![PauliTerm::z(1), PauliTerm::y(5), PauliTerm::x(8)],
            vec![PauliTerm::x(6), PauliTerm::y(9)],
            vec![PauliTerm::z(3), PauliTerm::z(4)],
            vec![PauliTerm::y(5), PauliTerm::x(5 + 1)],
        ];

        for center in [0, 4, 5, n - 1] {
            let mut canonical = base.clone();
            if canonical.center.is_some() {
                canonical.move_center(center);
            } else {
                canonical.establish_center(center);
            }
            assert_eq!(canonical.center, Some(center));

            // Scale center tensor so unnormalized chains are exercised as well.
            for z in &mut canonical.sites[center].data {
                *z *= Complex64::new(0.75, 0.25);
            }

            let mut uncentered = canonical.clone();
            uncentered.center = None;

            let got_windowed = canonical.windowed_pauli_expectations(&observables).unwrap();
            let want_windowed = uncentered
                .windowed_pauli_expectations(&observables)
                .unwrap();
            for (i, (&g, &w)) in got_windowed.iter().zip(&want_windowed).enumerate() {
                assert!(
                    (g - w).abs() < 1e-11,
                    "center={center} windowed obs {i}: got {g} want {w}"
                );
            }

            for (i, obs) in observables.iter().enumerate() {
                let factors = mps_pauli_factors(obs);
                let got = canonical.pauli_expectation(&factors).unwrap();
                let want = uncentered.pauli_expectation(&factors).unwrap();
                assert!(
                    (got - want).norm() < 1e-11,
                    "center={center} single obs {i}: got {got:?} want {want:?}"
                );
            }
        }
    }
}
