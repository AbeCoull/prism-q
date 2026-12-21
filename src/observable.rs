//! Weighted Pauli-sum observables: construction, arithmetic, qubit-wise-commuting
//! grouping, validation, and mask/table representations shared across circuits,
//! backends, GPU kernels, and simulation engines.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use num_complex::Complex64;

use crate::error::{PrismError, Result};
use crate::metadata::RunMetadata;
use crate::pauli::{PauliAxis, PauliTerm};

/// Weighted sum of joint Pauli observables, `H = sum_k c_k P_k`.
///
/// Terms are kept canonical: factors sorted by qubit, identical Pauli strings
/// merged by summing coefficients, terms ordered by string. An empty factor
/// list is the identity and contributes its coefficient as a constant offset.
/// The qubit-wise-commuting grouping the grouped evaluation route uses is
/// computed lazily and cached; mutation invalidates the cache.
#[derive(Debug, Clone, Default)]
pub struct PauliObservable {
    terms: Vec<(f64, Vec<PauliTerm>)>,
    grouping: OnceLock<Grouping>,
}

impl PauliObservable {
    pub fn new() -> Self {
        Self::default()
    }

    /// Build from `(coefficient, factors)` pairs, the Hamiltonian shape
    /// [`Simulate::expectation_gradient`] takes.
    ///
    /// [`Simulate::expectation_gradient`]: crate::sim::Simulate::expectation_gradient
    pub fn from_terms(terms: impl IntoIterator<Item = (f64, Vec<PauliTerm>)>) -> Result<Self> {
        let mut observable = Self::new();
        for (coefficient, factors) in terms {
            observable.add_term(coefficient, factors)?;
        }
        Ok(observable)
    }

    /// Add `coefficient` times the Pauli string `factors`, merging into an
    /// existing term with the same string.
    ///
    /// # Errors
    /// Rejects a non-finite coefficient and duplicate factors on one qubit.
    pub fn add_term(&mut self, coefficient: f64, mut factors: Vec<PauliTerm>) -> Result<()> {
        if !coefficient.is_finite() {
            return Err(PrismError::InvalidParameter {
                message: format!("observable coefficient {coefficient} is not finite"),
            });
        }
        factors.sort_unstable_by_key(|term| term.qubit);
        if let Some(pair) = factors
            .windows(2)
            .find(|pair| pair[0].qubit == pair[1].qubit)
        {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "joint Pauli observable has duplicate factor on qubit {}",
                    pair[0].qubit
                ),
            });
        }
        self.merge_term(coefficient, factors);
        Ok(())
    }

    fn merge_term(&mut self, coefficient: f64, factors: Vec<PauliTerm>) {
        match self
            .terms
            .binary_search_by(|(_, existing)| existing.as_slice().cmp(&factors))
        {
            Ok(i) => self.terms[i].0 += coefficient,
            Err(i) => self.terms.insert(i, (coefficient, factors)),
        }
        self.grouping = OnceLock::new();
    }

    /// Canonical `(coefficient, factors)` pairs, ordered by Pauli string.
    pub fn terms(&self) -> &[(f64, Vec<PauliTerm>)] {
        &self.terms
    }

    pub fn num_terms(&self) -> usize {
        self.terms.len()
    }

    /// Number of qubit-wise-commuting groups, computing the grouping if
    /// needed. Identity terms belong to no group.
    pub fn num_groups(&self) -> usize {
        self.grouping().groups.len()
    }

    pub(crate) fn grouping(&self) -> &Grouping {
        self.grouping.get_or_init(|| compute_grouping(&self.terms))
    }

    /// The constant term's coefficient and the rest of the sum.
    ///
    /// `Var(H + cI) = Var(H)`, so a variance squares the traceless part rather
    /// than the whole sum: at a large `c` the constant dominates both `<H^2>`
    /// and `<H>^2` and the difference loses the spread it was meant to report.
    pub(crate) fn split_identity(&self) -> (f64, PauliObservable) {
        let mut offset = 0.0;
        let mut rest = PauliObservable::new();
        for (coefficient, string) in &self.terms {
            if string.is_empty() {
                offset += coefficient;
            } else {
                rest.merge_term(*coefficient, string.clone());
            }
        }
        (offset, rest)
    }

    /// `H^2` as a Pauli sum, the second moment [`Simulate::observable_variance`]
    /// reads `Var(H) = <H^2> - <H>^2` from.
    ///
    /// Every coefficient of the square is real. Two Pauli strings either
    /// commute, and their product carries no phase, or anticommute, and the
    /// `(j, k)` and `(k, j)` products carry opposite imaginary phases that
    /// cancel. Phases are tracked as powers of `i` so that cancellation is
    /// exact rather than a subtraction of two nearly equal floats.
    ///
    /// Costs `T^2` string products over `T` terms, so it suits the tensor
    /// products and small Hermitian matrices an observable request names
    /// rather than a molecular Hamiltonian.
    ///
    /// [`Simulate::observable_variance`]: crate::sim::Simulate::observable_variance
    pub(crate) fn square(&self) -> PauliObservable {
        let mut accumulated: BTreeMap<Vec<PauliTerm>, f64> = BTreeMap::new();
        for (left, left_string) in &self.terms {
            for (right, right_string) in &self.terms {
                let (phase, product) = multiply_pauli_strings(left_string, right_string);
                if phase % 2 == 1 {
                    continue;
                }
                let sign = if phase == 0 { 1.0 } else { -1.0 };
                *accumulated.entry(product).or_insert(0.0) += sign * left * right;
            }
        }
        let norm = self.terms.iter().map(|(c, _)| c.abs()).sum::<f64>();
        let tolerance = f64::EPSILON * norm * norm * self.terms.len().max(1) as f64;
        let mut squared = PauliObservable::new();
        for (string, coefficient) in accumulated {
            if coefficient.abs() > tolerance {
                squared.merge_term(coefficient, string);
            }
        }
        squared
    }
}

/// Write the product of two sorted Pauli strings into `out`, returning
/// `(power of i, output length)`. `out.len()` must be at least `left.len() + right.len()`.
fn multiply_pauli_strings_into(
    left: &[PauliTerm],
    right: &[PauliTerm],
    out: &mut [PauliTerm],
) -> (u32, usize) {
    let mut phase = 0u32;
    let mut len = 0usize;
    let (mut i, mut j) = (0, 0);
    while i < left.len() && j < right.len() {
        let (a, b) = (left[i], right[j]);
        match a.qubit.cmp(&b.qubit) {
            std::cmp::Ordering::Less => {
                out[len] = a;
                len += 1;
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                out[len] = b;
                len += 1;
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                if let Some((step, axis)) = multiply_pauli_axes(a.axis, b.axis) {
                    phase = (phase + step) % 4;
                    out[len] = PauliTerm::new(a.qubit, axis);
                    len += 1;
                }
                i += 1;
                j += 1;
            }
        }
    }
    while i < left.len() {
        out[len] = left[i];
        len += 1;
        i += 1;
    }
    while j < right.len() {
        out[len] = right[j];
        len += 1;
        j += 1;
    }
    (phase, len)
}

/// Product of two sorted Pauli strings as `(power of i, string)`.
fn multiply_pauli_strings(left: &[PauliTerm], right: &[PauliTerm]) -> (u32, Vec<PauliTerm>) {
    let mut product = vec![PauliTerm::x(0); left.len() + right.len()];
    let (phase, len) = multiply_pauli_strings_into(left, right, &mut product);
    product.truncate(len);
    (phase, product)
}

/// `a * b` on one qubit as `(power of i, axis)`, `None` when the two axes
/// agree and the product is the identity.
fn multiply_pauli_axes(a: PauliAxis, b: PauliAxis) -> Option<(u32, PauliAxis)> {
    use PauliAxis::{X, Y, Z};
    match (a, b) {
        (X, Y) => Some((1, Z)),
        (Y, Z) => Some((1, X)),
        (Z, X) => Some((1, Y)),
        (Y, X) => Some((3, Z)),
        (Z, Y) => Some((3, X)),
        (X, Z) => Some((3, Y)),
        _ => None,
    }
}

impl std::ops::Add for PauliObservable {
    type Output = PauliObservable;

    fn add(mut self, rhs: PauliObservable) -> PauliObservable {
        for (coefficient, factors) in rhs.terms {
            self.merge_term(coefficient, factors);
        }
        self
    }
}

impl std::ops::Sub for PauliObservable {
    type Output = PauliObservable;

    fn sub(self, rhs: PauliObservable) -> PauliObservable {
        self + (-rhs)
    }
}

impl std::ops::Neg for PauliObservable {
    type Output = PauliObservable;

    fn neg(mut self) -> PauliObservable {
        for (coefficient, _) in &mut self.terms {
            *coefficient = -*coefficient;
        }
        self
    }
}

impl std::ops::Mul<f64> for PauliObservable {
    type Output = PauliObservable;

    fn mul(mut self, rhs: f64) -> PauliObservable {
        for (coefficient, _) in &mut self.terms {
            *coefficient *= rhs;
        }
        self
    }
}

/// Weighted-observable expectation with the grouped-measurement variance.
#[derive(Debug, Clone)]
pub struct ObservableExpectation {
    /// `<H> = sum_k c_k <P_k>`, including identity-term constants.
    pub mean: f64,
    /// Sum of per-group variances `Var(H_g) = <H_g^2> - <H_g>^2`, each exact
    /// in the output state. This is the variance of a grouped measurement
    /// estimate drawing one shot per commuting group; with `S_g` shots on
    /// group `g` the estimator variance is `sum_g Var(H_g) / S_g`. It equals
    /// `Var(H)` of the full operator only when one group covers every term,
    /// since cross-group covariances are excluded. `None` on a route that
    /// evaluates term by term without the grouped traversal.
    pub variance: Option<f64>,
    /// Per-group `Var(H_g)` in grouping order, the input to shot allocation.
    pub group_variances: Option<Vec<f64>>,
    /// Standard error of `mean` when a sampling route estimated the per-term
    /// values, `None` for analytic routes.
    pub std_error: Option<f64>,
    pub metadata: RunMetadata,
}

/// Qubit-wise-commuting grouping over an observable's non-identity terms.
#[derive(Debug, Clone)]
pub(crate) struct Grouping {
    pub(crate) groups: Vec<QwcGroup>,
}

/// One commuting set: member term indices plus per-qubit axis-assignment
/// words. A qubit's assigned axis is X when only its `axis_x` bit is set, Z
/// when only `axis_z`, Y when both; unset bits are unconstrained.
#[derive(Debug, Clone)]
pub(crate) struct QwcGroup {
    pub(crate) term_indices: Vec<usize>,
    axis_x: Vec<u64>,
    axis_z: Vec<u64>,
}

impl QwcGroup {
    fn accepts(&self, tx: &[u64], tz: &[u64]) -> bool {
        for w in 0..tx.len() {
            let shared = (tx[w] | tz[w]) & (self.axis_x[w] | self.axis_z[w]);
            if ((tx[w] ^ self.axis_x[w]) | (tz[w] ^ self.axis_z[w])) & shared != 0 {
                return false;
            }
        }
        true
    }

    fn absorb(&mut self, index: usize, tx: &[u64], tz: &[u64]) {
        for w in 0..tx.len() {
            self.axis_x[w] |= tx[w];
            self.axis_z[w] |= tz[w];
        }
        self.term_indices.push(index);
    }

    /// Whether every assigned axis is Z, so members evaluate on the
    /// unrotated state.
    pub(crate) fn is_z_only(&self) -> bool {
        self.axis_x.iter().all(|&word| word == 0)
    }

    /// Qubit masks `(x, y)` of the group's X-assigned and Y-assigned qubits.
    /// [`rotate_to_z_basis`](crate::backend::pauli_eval::rotate_to_z_basis) on them sends each member string to a plus-sign Z
    /// string on the same support. Statevector widths fit one word.
    pub(crate) fn rotation_masks(&self) -> (usize, usize) {
        let (x, z) = (self.axis_x[0], self.axis_z[0]);
        ((x & !z) as usize, (x & z) as usize)
    }
}

fn compute_grouping(terms: &[(f64, Vec<PauliTerm>)]) -> Grouping {
    let max_qubit = terms
        .iter()
        .flat_map(|(_, factors)| factors.iter())
        .map(|term| term.qubit)
        .max();
    let num_words = max_qubit.map_or(0, |q| q / 64 + 1);

    // First-fit-decreasing on factor count, index-stable for determinism.
    let mut order: Vec<usize> = (0..terms.len())
        .filter(|&i| !terms[i].1.is_empty())
        .collect();
    order.sort_by(|&a, &b| terms[b].1.len().cmp(&terms[a].1.len()).then(a.cmp(&b)));

    let mut groups: Vec<QwcGroup> = Vec::new();
    let mut tx = vec![0u64; num_words];
    let mut tz = vec![0u64; num_words];
    for &index in &order {
        tx.fill(0);
        tz.fill(0);
        for term in &terms[index].1 {
            let bit = 1u64 << (term.qubit % 64);
            match term.axis {
                PauliAxis::X => tx[term.qubit / 64] |= bit,
                PauliAxis::Z => tz[term.qubit / 64] |= bit,
                PauliAxis::Y => {
                    tx[term.qubit / 64] |= bit;
                    tz[term.qubit / 64] |= bit;
                }
            }
        }
        match groups.iter_mut().find(|group| group.accepts(&tx, &tz)) {
            Some(group) => group.absorb(index, &tx, &tz),
            None => groups.push(QwcGroup {
                term_indices: vec![index],
                axis_x: tx.clone(),
                axis_z: tz.clone(),
            }),
        }
    }
    Grouping { groups }
}

/// Reject out-of-range qubits and duplicate factors in a joint Pauli
/// observable.
///
/// Same checks [`pauli_masks`] makes, without its `1 << qubit` mask width, so
/// it also covers the backends that run past 64 qubits.
pub(crate) fn validate_observable(observable: &[PauliTerm], num_qubits: usize) -> Result<()> {
    let mut seen = vec![false; num_qubits];
    validate_observable_with_scratch(observable, num_qubits, &mut seen)
}

/// Reject out-of-range qubits and duplicate factors across a list of joint
/// Pauli observables, reusing one scratch buffer across the list.
pub(crate) fn validate_observables(
    observables: &[Vec<PauliTerm>],
    num_qubits: usize,
) -> Result<()> {
    if observables.is_empty() {
        return Ok(());
    }
    let mut seen = vec![false; num_qubits];
    for obs in observables {
        validate_observable_with_scratch(obs, num_qubits, &mut seen)?;
    }
    Ok(())
}

/// Reject out-of-range qubits and duplicate factors across a weighted Pauli
/// sum, reusing one scratch buffer across all terms.
pub(crate) fn validate_weighted_observable(
    terms: &[(f64, Vec<PauliTerm>)],
    num_qubits: usize,
) -> Result<()> {
    if terms.is_empty() {
        return Ok(());
    }
    let mut seen = vec![false; num_qubits];
    for (_, obs) in terms {
        validate_observable_with_scratch(obs, num_qubits, &mut seen)?;
    }
    Ok(())
}

fn validate_observable_with_scratch(
    observable: &[PauliTerm],
    num_qubits: usize,
    seen: &mut [bool],
) -> Result<()> {
    for (idx, term) in observable.iter().enumerate() {
        if term.qubit >= num_qubits {
            for prev in &observable[..idx] {
                seen[prev.qubit] = false;
            }
            return Err(PrismError::InvalidQubit {
                index: term.qubit,
                register_size: num_qubits,
            });
        }
        if seen[term.qubit] {
            for prev in &observable[..idx] {
                seen[prev.qubit] = false;
            }
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "joint Pauli observable has duplicate factor on qubit {}",
                    term.qubit
                ),
            });
        }
        seen[term.qubit] = true;
    }
    for term in observable {
        seen[term.qubit] = false;
    }
    Ok(())
}

/// Validate a joint Pauli observable and reduce it to `(Xmask, Zmask, #Y)`,
/// where `Xmask` covers X and Y factors and `Zmask` covers Z and Y factors.
pub(crate) fn pauli_masks(
    observable: &[PauliTerm],
    num_qubits: usize,
) -> Result<(usize, usize, u32)> {
    let mut xmask = 0usize;
    let mut zmask = 0usize;
    let mut num_y = 0u32;
    let mut seen = vec![false; num_qubits];
    for term in observable {
        if term.qubit >= num_qubits {
            return Err(PrismError::InvalidQubit {
                index: term.qubit,
                register_size: num_qubits,
            });
        }
        if seen[term.qubit] {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "joint Pauli observable has duplicate factor on qubit {}",
                    term.qubit
                ),
            });
        }
        seen[term.qubit] = true;
        let bit = 1usize << term.qubit;
        match term.axis {
            PauliAxis::X => xmask |= bit,
            PauliAxis::Z => zmask |= bit,
            PauliAxis::Y => {
                xmask |= bit;
                zmask |= bit;
                num_y += 1;
            }
        }
    }
    Ok((xmask, zmask, num_y))
}

/// `i^{num_y}`, the phase a joint Pauli picks up from its Y factors.
#[inline]
pub(crate) fn i_pow(num_y: u32) -> Complex64 {
    match num_y % 4 {
        0 => Complex64::new(1.0, 0.0),
        1 => Complex64::new(0.0, 1.0),
        2 => Complex64::new(-1.0, 0.0),
        _ => Complex64::new(0.0, -1.0),
    }
}

/// A weighted Pauli sum grouped by X pattern, for evaluating `H|psi>` one index at a
/// time: group `g` covers terms `offsets[g]..offsets[g + 1]`, all with X mask `xs[g]`,
/// and term `t` carries its Z mask and `coefficient * i^num_y`.
pub(crate) struct OperatorTable {
    pub(crate) xs: Vec<usize>,
    pub(crate) offsets: Vec<usize>,
    pub(crate) zs: Vec<usize>,
    pub(crate) coefficients: Vec<Complex64>,
}

impl OperatorTable {
    pub(crate) fn new(terms: &[(f64, (usize, usize, u32))]) -> Self {
        let mut by_x: BTreeMap<usize, Vec<(usize, Complex64)>> = BTreeMap::new();
        for &(c, (xmask, zmask, num_y)) in terms {
            by_x.entry(xmask)
                .or_default()
                .push((zmask, i_pow(num_y) * c));
        }
        let mut table = OperatorTable {
            xs: Vec::with_capacity(by_x.len()),
            offsets: vec![0],
            zs: Vec::with_capacity(terms.len()),
            coefficients: Vec::with_capacity(terms.len()),
        };
        for (xmask, group) in by_x {
            table.xs.push(xmask);
            for (zmask, coefficient) in group {
                table.zs.push(zmask);
                table.coefficients.push(coefficient);
            }
            table.offsets.push(table.zs.len());
        }
        table
    }
}

/// Interleave the two accumulator families back into observable order.
///
/// Entries of `z_sum` and `g_sum` are in `masks` order within their family:
/// the `i`-th `xmask == 0` entry of `masks` reads `z_sum[i]`, and the `i`-th
/// `xmask != 0` entry reads `g_sum[i]`.
pub(crate) fn finish_expectations(
    masks: &[(usize, usize, u32)],
    z_sum: &[f64],
    g_sum: &[Complex64],
    norm: f64,
) -> Vec<f64> {
    let (mut zi, mut gi) = (0, 0);
    masks
        .iter()
        .map(|&(xmask, _, num_y)| {
            if xmask == 0 {
                zi += 1;
                z_sum[zi - 1] / norm
            } else {
                gi += 1;
                (g_sum[gi - 1] * i_pow(num_y)).re / norm
            }
        })
        .collect()
}

#[cfg(any(kani, test))]
mod observable_proofs {
    #[cfg(test)]
    use super::multiply_pauli_strings;
    use super::{QwcGroup, multiply_pauli_axes, multiply_pauli_strings_into};
    use crate::pauli::{PauliAxis, PauliTerm};

    fn axis_from_u8(v: u8) -> PauliAxis {
        match v % 3 {
            0 => PauliAxis::X,
            1 => PauliAxis::Y,
            _ => PauliAxis::Z,
        }
    }

    fn check_axis_group_laws(a: PauliAxis, b: PauliAxis, c: PauliAxis) {
        assert_eq!(PauliAxis::from_letter(a.letter()), Some(a));
        assert_eq!(multiply_pauli_axes(a, a), None);

        let ab = multiply_pauli_axes(a, b);
        let ba = multiply_pauli_axes(b, a);
        if a == b {
            assert_eq!(ab, None);
            assert_eq!(ba, None);
        } else {
            let (p_ab, ax_ab) = ab.unwrap();
            let (p_ba, ax_ba) = ba.unwrap();
            assert_eq!(ax_ab, ax_ba);
            assert_eq!((p_ab + p_ba) % 4, 0);
            assert_ne!(ax_ab, a);
            assert_ne!(ax_ab, b);
        }

        // Associativity of (a * b) * c == a * (b * c) in the single-qubit Pauli group
        let mul_opt = |x: (u32, Option<PauliAxis>), y: PauliAxis| -> (u32, Option<PauliAxis>) {
            match x.1 {
                None => (x.0 % 4, Some(y)),
                Some(ax) => match multiply_pauli_axes(ax, y) {
                    None => (x.0 % 4, None),
                    Some((p, r)) => ((x.0 + p) % 4, Some(r)),
                },
            }
        };
        let lhs = mul_opt(mul_opt((0, Some(a)), b), c);
        let bc = match multiply_pauli_axes(b, c) {
            None => (0, None),
            Some((p, r)) => (p, Some(r)),
        };
        let rhs = match bc.1 {
            None => (bc.0 % 4, Some(a)),
            Some(ax) => match multiply_pauli_axes(a, ax) {
                None => (bc.0 % 4, None),
                Some((p, r)) => ((bc.0 + p) % 4, Some(r)),
            },
        };
        assert_eq!(lhs, rhs);
    }

    fn check_pauli_string_mul_into(left: &[PauliTerm], right: &[PauliTerm]) {
        let mut buf_self = [PauliTerm::x(0); 4];
        let (p_self, len_self) = multiply_pauli_strings_into(left, left, &mut buf_self);
        assert_eq!(p_self % 4, 0);
        assert_eq!(len_self, 0);

        let mut buf_ab = [PauliTerm::x(0); 4];
        let mut buf_ba = [PauliTerm::x(0); 4];
        let (p_ab, len_ab) = multiply_pauli_strings_into(left, right, &mut buf_ab);
        let (p_ba, len_ba) = multiply_pauli_strings_into(right, left, &mut buf_ba);
        assert_eq!(len_ab, len_ba);
        for i in 0..len_ab {
            assert_eq!(buf_ab[i].qubit, buf_ba[i].qubit);
            assert_eq!(buf_ab[i].axis, buf_ba[i].axis);
            if i > 0 {
                assert!(buf_ab[i - 1].qubit < buf_ab[i].qubit);
            }
        }
        let mut anti = 0usize;
        for a in left {
            for b in right {
                if a.qubit == b.qubit && a.axis != b.axis {
                    anti += 1;
                }
            }
        }
        if anti.is_multiple_of(2) {
            assert_eq!(p_ab % 4, p_ba % 4);
        } else {
            assert_eq!(p_ab % 4, (p_ba + 2) % 4);
        }
    }

    #[cfg(test)]
    fn check_pauli_string_mul(left: &[PauliTerm], right: &[PauliTerm]) {
        check_pauli_string_mul_into(left, right);
        let (p_self, prod_self) = multiply_pauli_strings(left, left);
        assert_eq!(p_self % 4, 0);
        assert!(prod_self.is_empty());

        let (p_ab, prod_ab) = multiply_pauli_strings(left, right);
        let (p_ba, prod_ba) = multiply_pauli_strings(right, left);
        assert_eq!(prod_ab, prod_ba);
        for w in prod_ab.windows(2) {
            assert!(w[0].qubit < w[1].qubit);
        }
        let mut anti = 0usize;
        for a in left {
            for b in right {
                if a.qubit == b.qubit && a.axis != b.axis {
                    anti += 1;
                }
            }
        }
        if anti.is_multiple_of(2) {
            assert_eq!(p_ab % 4, p_ba % 4);
        } else {
            assert_eq!(p_ab % 4, (p_ba + 2) % 4);
        }
    }

    fn check_qwc_group_sound(tx1: u64, tz1: u64, tx2: u64, tz2: u64) {
        let mut group = QwcGroup {
            term_indices: Vec::new(),
            axis_x: vec![0u64],
            axis_z: vec![0u64],
        };
        assert!(group.accepts(&[tx1], &[tz1]));
        group.absorb(0, &[tx1], &[tz1]);
        assert!(group.accepts(&[tx1], &[tz1]));

        let accepted = group.accepts(&[tx2], &[tz2]);
        // Qubit-wise commutation: on every qubit where both terms act, their (x, z) axes match
        let shared = (tx1 | tz1) & (tx2 | tz2);
        let qwc = (((tx1 ^ tx2) | (tz1 ^ tz2)) & shared) == 0;
        assert_eq!(accepted, qwc);

        if accepted {
            group.absorb(1, &[tx2], &[tz2]);
            assert!(group.accepts(&[tx1], &[tz1]));
            assert!(group.accepts(&[tx2], &[tz2]));
            let (x_mask, y_mask) = group.rotation_masks();
            assert_eq!(x_mask & y_mask, 0);
            assert_eq!((x_mask | y_mask) == 0, group.is_z_only());
        }
    }

    #[cfg(kani)]
    mod proofs {
        use super::*;

        #[kani::proof]
        fn pauli_axis_multiplication_group_laws() {
            let a = axis_from_u8(kani::any());
            let b = axis_from_u8(kani::any());
            let c = axis_from_u8(kani::any());
            check_axis_group_laws(a, b, c);
        }

        #[kani::proof]
        #[kani::unwind(6)]
        fn pauli_string_mul_sorted_self_inverse_and_commutation() {
            let q0: usize = kani::any();
            let q1: usize = kani::any();
            let r0: usize = kani::any();
            let r1: usize = kani::any();
            kani::assume(q0 < q1 && r0 < r1);

            let left = [
                PauliTerm::new(q0, axis_from_u8(kani::any())),
                PauliTerm::new(q1, axis_from_u8(kani::any())),
            ];
            let right = [
                PauliTerm::new(r0, axis_from_u8(kani::any())),
                PauliTerm::new(r1, axis_from_u8(kani::any())),
            ];
            check_pauli_string_mul_into(&left, &right);
        }

        #[kani::proof]
        #[kani::unwind(4)]
        fn qwc_group_accepts_and_rotation_masks_sound() {
            check_qwc_group_sound(kani::any(), kani::any(), kani::any(), kani::any());
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use rand::{RngExt, SeedableRng};
        use rand_chacha::ChaCha8Rng;

        #[test]
        fn observable_algebra_proof_invariants() {
            let axes = [PauliAxis::X, PauliAxis::Y, PauliAxis::Z];
            for a in axes {
                for b in axes {
                    for c in axes {
                        check_axis_group_laws(a, b, c);
                    }
                }
            }
            let mut rng = ChaCha8Rng::seed_from_u64(42);
            for _ in 0..128 {
                let q0 = rng.random_range(0..4);
                let q1 = rng.random_range(q0 + 1..8);
                let r0 = rng.random_range(0..4);
                let r1 = rng.random_range(r0 + 1..8);
                let left = [
                    PauliTerm::new(q0, axis_from_u8(rng.random())),
                    PauliTerm::new(q1, axis_from_u8(rng.random())),
                ];
                let right = [
                    PauliTerm::new(r0, axis_from_u8(rng.random())),
                    PauliTerm::new(r1, axis_from_u8(rng.random())),
                ];
                check_pauli_string_mul(&left, &right);
                check_qwc_group_sound(rng.random(), rng.random(), rng.random(), rng.random());
            }
        }
    }
}
