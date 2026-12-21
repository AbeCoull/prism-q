//! Pauli operators, compact logical Paulis, and GF(2) symplectic basis algebra.

use num_complex::Complex64;

use crate::error::{PrismError, Result};

/// Identity Pauli index (`0`).
pub const PAULI_I: u8 = 0;
/// Pauli-X index (`1`).
pub const PAULI_X: u8 = 1;
/// Pauli-Y index (`2`).
pub const PAULI_Y: u8 = 2;
/// Pauli-Z index (`3`).
pub const PAULI_Z: u8 = 3;

/// `PAULI_MUL_OP[a][b]` gives `c` such that `P_a P_b = i^{phase} P_c`.
pub(crate) const PAULI_MUL_OP: [[u8; 4]; 4] =
    [[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]];

/// `PAULI_MUL_PHASE[a][b]` gives `phase in 0..4` such that `P_a P_b = i^{phase} P_c`.
pub(crate) const PAULI_MUL_PHASE: [[u8; 4]; 4] =
    [[0, 0, 0, 0], [0, 0, 1, 3], [0, 3, 0, 1], [0, 1, 3, 0]];

/// Powers of the imaginary unit `i^p` for `p in 0..4`.
pub(crate) const I_POW: [Complex64; 4] = [
    Complex64::new(1.0, 0.0),
    Complex64::new(0.0, 1.0),
    Complex64::new(-1.0, 0.0),
    Complex64::new(0.0, -1.0),
];

/// Symplectic inner product of two single-qubit Paulis (`1` if anticommuting, `0` otherwise).
#[inline(always)]
pub(crate) const fn pauli_anticommutes(a: u8, b: u8) -> u8 {
    ((a != 0) && (b != 0) && (a != b)) as u8
}

/// Packed `n`-qubit Pauli operator `i^{phase} * tensor_j P_j` with `phase in 0..4`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PauliOp {
    pub n: usize,
    pub(crate) x: Vec<u64>,
    pub(crate) z: Vec<u64>,
    pub(crate) phase: u8,
}

impl PauliOp {
    /// Construct the `n`-qubit identity operator `+I`.
    pub fn identity(n: usize) -> Self {
        let words = n.div_ceil(64);
        Self {
            n,
            x: vec![0u64; words],
            z: vec![0u64; words],
            phase: 0,
        }
    }

    /// Construct a `+1` Pauli from `(qubit, pauli)` pairs (`0=I, 1=X, 2=Y, 3=Z`).
    pub fn from_terms(n: usize, terms: &[(usize, u8)]) -> Self {
        let mut op = Self::identity(n);
        for &(q, p) in terms {
            debug_assert!(q < n && p < 4);
            op.set(q, p);
        }
        op
    }

    /// Parse a Pauli string such as `"XZZXI"` with an optional leading `'+'` or `'-'`.
    pub fn from_pauli_str(s: &str) -> Result<Self> {
        let (phase, body) = if let Some(rest) = s.strip_prefix('-') {
            (2u8, rest)
        } else if let Some(rest) = s.strip_prefix('+') {
            (0u8, rest)
        } else {
            (0u8, s)
        };
        let n = body.len();
        let mut op = Self::identity(n);
        op.phase = phase;
        for (q, ch) in body.chars().enumerate() {
            let p = match ch {
                'I' => PAULI_I,
                'X' => PAULI_X,
                'Y' => PAULI_Y,
                'Z' => PAULI_Z,
                other => {
                    return Err(PrismError::InvalidParameter {
                        message: format!("invalid Pauli character `{other}`"),
                    });
                }
            };
            op.set(q, p);
        }
        Ok(op)
    }

    /// Read the Pauli index on qubit `q` (`0=I, 1=X, 2=Y, 3=Z`).
    #[inline(always)]
    pub fn get(&self, q: usize) -> u8 {
        let w = q / 64;
        let b = q % 64;
        let xb = ((self.x[w] >> b) & 1) as u8;
        let zb = ((self.z[w] >> b) & 1) as u8;
        match (xb, zb) {
            (0, 0) => PAULI_I,
            (1, 0) => PAULI_X,
            (1, 1) => PAULI_Y,
            (0, 1) => PAULI_Z,
            _ => unreachable!(),
        }
    }

    /// Set the Pauli index on qubit `q` (`0=I, 1=X, 2=Y, 3=Z`).
    #[inline(always)]
    pub fn set(&mut self, q: usize, p: u8) {
        let w = q / 64;
        let mask = 1u64 << (q % 64);
        let has_x = p == PAULI_X || p == PAULI_Y;
        let has_z = p == PAULI_Z || p == PAULI_Y;
        if has_x {
            self.x[w] |= mask;
        } else {
            self.x[w] &= !mask;
        }
        if has_z {
            self.z[w] |= mask;
        } else {
            self.z[w] &= !mask;
        }
    }

    /// Return the Hamming weight (count of non-identity sites).
    pub fn weight(&self) -> usize {
        self.x
            .iter()
            .zip(&self.z)
            .map(|(&xw, &zw)| (xw | zw).count_ones() as usize)
            .sum()
    }

    /// Return non-identity `(qubit, pauli)` pairs in ascending qubit order.
    pub fn support(&self) -> Vec<(usize, u8)> {
        let mut out = Vec::with_capacity(self.weight());
        for w in 0..self.x.len() {
            let mut active = self.x[w] | self.z[w];
            while active != 0 {
                let b = active.trailing_zeros() as usize;
                let q = w * 64 + b;
                if q < self.n {
                    out.push((q, self.get(q)));
                }
                active &= active - 1;
            }
        }
        out
    }

    /// Return the symplectic inner product (`1` if anticommuting, `0` if commuting).
    #[inline]
    pub fn symplectic_inner(&self, other: &Self) -> u8 {
        debug_assert_eq!(self.n, other.n);
        let mut parity = 0u32;
        for w in 0..self.x.len() {
            parity ^= ((self.x[w] & other.z[w]) ^ (self.z[w] & other.x[w])).count_ones();
        }
        (parity & 1) as u8
    }

    /// Return `true` when `self` and `other` commute.
    #[inline]
    pub fn commutes(&self, other: &Self) -> bool {
        self.symplectic_inner(other) == 0
    }

    /// Multiply `self * other`, preserving the exact `Z_4` phase `i^{phase}`.
    pub fn mul(&self, other: &Self) -> Self {
        debug_assert_eq!(self.n, other.n);
        let mut phase = (self.phase + other.phase) & 3;
        let words = self.x.len();
        let mut x = vec![0u64; words];
        let mut z = vec![0u64; words];
        for w in 0..words {
            let ax = self.x[w];
            let az = self.z[w];
            let bx = other.x[w];
            let bz = other.z[w];
            x[w] = ax ^ bx;
            z[w] = az ^ bz;

            let plus_i = (ax & !az & bx & bz) | (ax & az & !bx & bz) | (!ax & az & bx & !bz);
            let minus_i = (ax & az & bx & !bz) | (!ax & az & bx & bz) | (ax & !az & !bx & bz);
            let delta = (plus_i.count_ones() + 3 * minus_i.count_ones()) & 3;
            phase = (phase + delta as u8) & 3;
        }
        Self {
            n: self.n,
            x,
            z,
            phase,
        }
    }

    /// Multiply in place: `self <- self * other`.
    pub fn mul_assign(&mut self, other: &Self) {
        *self = self.mul(other);
    }

    /// Return the complex phase factor `i^{phase}`.
    #[inline(always)]
    pub fn phase_complex(&self) -> Complex64 {
        I_POW[(self.phase & 3) as usize]
    }

    /// Return a copy with global phase cleared (`phase = 0`).
    pub fn without_phase(&self) -> Self {
        Self {
            n: self.n,
            x: self.x.clone(),
            z: self.z.clone(),
            phase: 0,
        }
    }

    /// Return the global sign `+1` or `-1` for a Hermitian Pauli (`phase in {0, 2}`).
    #[inline]
    pub(crate) fn hermitian_sign(&self) -> i8 {
        debug_assert!(self.phase == 0 || self.phase == 2);
        if self.phase == 0 { 1 } else { -1 }
    }
}

/// Compact `k`-qubit Hermitian logical Pauli (`k <= 64`).
///
/// Bit `l` of `(x_bits, z_bits)` encodes logical qubit `l`: `(0,0)=I`, `(1,0)=X`,
/// `(0,1)=Z`, and `(1,1)=Y = i X Z`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, PartialOrd, Ord)]
pub struct LogicalPauli {
    pub x_bits: u64,
    pub z_bits: u64,
}

impl LogicalPauli {
    pub const IDENTITY: Self = Self {
        x_bits: 0,
        z_bits: 0,
    };

    #[inline(always)]
    pub const fn new(x_bits: u64, z_bits: u64) -> Self {
        Self { x_bits, z_bits }
    }

    /// Construct a single-qubit logical Pauli on logical index `qubit`.
    #[inline(always)]
    pub const fn single(qubit: usize, pauli: u8) -> Self {
        let mask = 1u64 << qubit;
        match pauli {
            PAULI_I => Self::IDENTITY,
            PAULI_X => Self {
                x_bits: mask,
                z_bits: 0,
            },
            PAULI_Y => Self {
                x_bits: mask,
                z_bits: mask,
            },
            PAULI_Z => Self {
                x_bits: 0,
                z_bits: mask,
            },
            _ => Self::IDENTITY,
        }
    }

    /// Return the single-qubit Pauli index (`0=I, 1=X, 2=Y, 3=Z`) on logical qubit `l`.
    #[inline(always)]
    pub const fn get(&self, l: usize) -> u8 {
        let xb = (self.x_bits >> l) & 1;
        let zb = (self.z_bits >> l) & 1;
        match (xb, zb) {
            (0, 0) => PAULI_I,
            (1, 0) => PAULI_X,
            (1, 1) => PAULI_Y,
            (0, 1) => PAULI_Z,
            _ => PAULI_I,
        }
    }

    /// Compute `self * other = i^{phase} * prod`, returning `(prod, phase in 0..4)`.
    #[inline]
    pub const fn mul_with_phase(self, other: Self) -> (Self, u8) {
        let ax = self.x_bits;
        let az = self.z_bits;
        let bx = other.x_bits;
        let bz = other.z_bits;
        let plus_i = (ax & !az & bx & bz) | (ax & az & !bx & bz) | (!ax & az & bx & !bz);
        let minus_i = (ax & az & bx & !bz) | (!ax & az & bx & bz) | (ax & !az & !bx & bz);
        let phase = ((plus_i.count_ones() + 3 * minus_i.count_ones()) & 3) as u8;
        (
            Self {
                x_bits: ax ^ bx,
                z_bits: az ^ bz,
            },
            phase,
        )
    }

    /// Enumerate all `4^k` logical Paulis for `k <= 8`.
    ///
    /// # Panics
    ///
    /// Panics if `k > 8`.
    pub fn all_for_k(k: usize) -> Vec<Self> {
        assert!(k <= 8, "all_for_k only valid for small k <= 8, got {k}");
        let count = 1usize << (2 * k);
        let mut out = Vec::with_capacity(count);
        for idx in 0..count {
            let mut x_bits = 0u64;
            let mut z_bits = 0u64;
            for l in 0..k {
                let p = ((idx >> (2 * l)) & 3) as u8;
                if p == PAULI_X || p == PAULI_Y {
                    x_bits |= 1u64 << l;
                }
                if p == PAULI_Z || p == PAULI_Y {
                    z_bits |= 1u64 << l;
                }
            }
            out.push(Self { x_bits, z_bits });
        }
        out
    }

    /// Accumulate `dst += coeff * self |src>` on a `2^k`-amplitude logical statevector.
    pub(crate) fn apply_add_to_state(
        &self,
        k: usize,
        coeff: Complex64,
        src: &[Complex64],
        dst: &mut [Complex64],
    ) {
        let dim = 1usize << k;
        debug_assert_eq!(src.len(), dim);
        debug_assert_eq!(dst.len(), dim);
        let x_mask = self.x_bits as usize;
        let z_mask = self.z_bits as usize;
        let y_count = (x_mask & z_mask).count_ones() as u8;
        let scaled = coeff * I_POW[(y_count & 3) as usize];
        for (in_idx, &amp) in src.iter().enumerate() {
            if amp == Complex64::new(0.0, 0.0) {
                continue;
            }
            let sign_odd = (in_idx & z_mask).count_ones() & 1 != 0;
            let out_idx = in_idx ^ x_mask;
            let contrib = scaled * amp;
            if sign_odd {
                dst[out_idx] -= contrib;
            } else {
                dst[out_idx] += contrib;
            }
        }
    }
}

/// Gauge decomposition of a Pauli witness `E*` with syndrome `Delta s`:
/// `D(Delta s) = i^{omega_phase} * g(alpha_indep) * bar_L * E*`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct GaugeDecomposition {
    pub syndrome_full: Vec<u8>,
    pub alpha_indep: Vec<u8>,
    pub logical: LogicalPauli,
    pub omega_phase: u8,
}

pub(crate) type IndepCheckBasis = (Vec<usize>, Vec<(usize, Vec<usize>)>);

/// Select a maximal GF(2)-independent subset of checks and express every redundant check
/// as an XOR sum of independent checks.
pub(crate) fn select_independent_checks(n: usize, checks: &[PauliOp]) -> Result<IndepCheckBasis> {
    let m_full = checks.len();
    let cols = 2 * n;
    let col_words = cols.div_ceil(64);
    let dep_words = m_full.div_ceil(64);

    let mut basis_rows: Vec<Vec<u64>> = Vec::new();
    let mut basis_pivots: Vec<usize> = Vec::new();
    let mut basis_deps: Vec<Vec<u64>> = Vec::new();
    let mut indep_indices = Vec::new();
    let mut redundant_deps = Vec::new();

    for (a, g) in checks.iter().enumerate() {
        let mut row = vec![0u64; col_words];
        for q in 0..n {
            let p = g.get(q);
            if p == PAULI_X || p == PAULI_Y {
                row[q / 64] |= 1u64 << (q % 64);
            }
            if p == PAULI_Z || p == PAULI_Y {
                let col = n + q;
                row[col / 64] |= 1u64 << (col % 64);
            }
        }
        let mut dep = vec![0u64; dep_words];

        for (bi, &piv) in basis_pivots.iter().enumerate() {
            if ((row[piv / 64] >> (piv % 64)) & 1) != 0 {
                for w in 0..col_words {
                    row[w] ^= basis_rows[bi][w];
                }
                for w in 0..dep_words {
                    dep[w] ^= basis_deps[bi][w];
                }
            }
        }

        if let Some(piv) = first_set_bit(&row) {
            let indep_pos = indep_indices.len();
            dep[indep_pos / 64] |= 1u64 << (indep_pos % 64);
            basis_rows.push(row);
            basis_pivots.push(piv);
            basis_deps.push(dep);
            indep_indices.push(a);
        } else {
            let mut dep_list = Vec::new();
            for pos in 0..indep_indices.len() {
                if ((dep[pos / 64] >> (pos % 64)) & 1) != 0 {
                    dep_list.push(pos);
                }
            }
            redundant_deps.push((a, dep_list));
        }
    }

    Ok((indep_indices, redundant_deps))
}

fn first_set_bit(words: &[u64]) -> Option<usize> {
    for (w, &val) in words.iter().enumerate() {
        if val != 0 {
            return Some(w * 64 + val.trailing_zeros() as usize);
        }
    }
    None
}

pub(crate) fn validate_logicals(
    n: usize,
    k: usize,
    indep_checks: &[PauliOp],
    lx: &[PauliOp],
    lz: &[PauliOp],
) -> Result<()> {
    if lx.len() != k || lz.len() != k {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "expected {k} logical X and Z generators, got ({}, {})",
                lx.len(),
                lz.len()
            ),
        });
    }
    for l in 0..k {
        if lx[l].n != n || lz[l].n != n {
            return Err(PrismError::InvalidParameter {
                message: format!("logical {l} has wrong qubit count"),
            });
        }
        if (lx[l].phase != 0 && lx[l].phase != 2) || (lz[l].phase != 0 && lz[l].phase != 2) {
            return Err(PrismError::InvalidParameter {
                message: format!("logical {l} must be Hermitian"),
            });
        }
        for (a, g) in indep_checks.iter().enumerate() {
            if !lx[l].commutes(g) || !lz[l].commutes(g) {
                return Err(PrismError::InvalidParameter {
                    message: format!("logical {l} anticommutes with check {a}"),
                });
            }
        }
        for l2 in 0..k {
            if !lx[l].commutes(&lx[l2]) || !lz[l].commutes(&lz[l2]) {
                return Err(PrismError::InvalidParameter {
                    message: format!("same-type logicals {l}, {l2} do not commute"),
                });
            }
            let expected = u8::from(l == l2);
            if lx[l].symplectic_inner(&lz[l2]) != expected {
                return Err(PrismError::InvalidParameter {
                    message: format!("logical X_{l}, Z_{l2} commutation mismatch"),
                });
            }
        }
    }
    Ok(())
}

/// Derive `k` canonical Hermitian logical pairs `(X_l, Z_l)` for an arbitrary stabilizer code.
pub(crate) fn derive_canonical_logicals(
    n: usize,
    k: usize,
    indep_checks: &[PauliOp],
    is_css: bool,
) -> Result<(Vec<PauliOp>, Vec<PauliOp>)> {
    if k == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    if is_css {
        return derive_css_logicals(n, k, indep_checks);
    }

    let m = indep_checks.len();
    let cols = 2 * n;
    let mut rows = Vec::with_capacity(m);
    for g in indep_checks {
        let mut r = vec![0u8; cols];
        for q in 0..n {
            let p = g.get(q);
            if p == PAULI_Z || p == PAULI_Y {
                r[q] = 1;
            }
            if p == PAULI_X || p == PAULI_Y {
                r[n + q] = 1;
            }
        }
        rows.push(r);
    }
    let null_basis = gf2_nullspace(&rows, cols);
    let mut span_rows: Vec<Vec<u8>> = indep_checks.iter().map(pauli_to_symp_vec).collect();
    let mut logical_vecs: Vec<PauliOp> = Vec::with_capacity(2 * k);
    for v in null_basis {
        if !in_gf2_span(&span_rows, &v) {
            span_rows.push(v.clone());
            logical_vecs.push(symp_vec_to_pauli(n, &v));
        }
    }
    if logical_vecs.len() != 2 * k {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "expected {} logical basis vectors, found {}",
                2 * k,
                logical_vecs.len()
            ),
        });
    }

    let mut pool = logical_vecs;
    let mut lx = Vec::with_capacity(k);
    let mut lz = Vec::with_capacity(k);
    while !pool.is_empty() {
        let a = pool.remove(0);
        let partner_idx = pool
            .iter()
            .position(|b| a.symplectic_inner(b) == 1)
            .ok_or_else(|| PrismError::InvalidParameter {
                message: "degenerate logical subspace in symplectic Gram-Schmidt".into(),
            })?;
        let b = pool.remove(partner_idx);
        for rem in &mut pool {
            if rem.symplectic_inner(&b) == 1 {
                *rem = rem.mul(&a).without_phase();
            }
            if rem.symplectic_inner(&a) == 1 {
                *rem = rem.mul(&b).without_phase();
            }
        }
        lx.push(a);
        lz.push(b);
    }
    Ok((lx, lz))
}

fn derive_css_logicals(
    n: usize,
    k: usize,
    indep_checks: &[PauliOp],
) -> Result<(Vec<PauliOp>, Vec<PauliOp>)> {
    let mut h_x: Vec<Vec<u8>> = Vec::new();
    let mut h_z: Vec<Vec<u8>> = Vec::new();
    for g in indep_checks {
        let has_x = g.x.iter().any(|&w| w != 0);
        let mut row = vec![0u8; n];
        for (q, _) in g.support() {
            row[q] = 1;
        }
        if has_x {
            h_x.push(row);
        } else {
            h_z.push(row);
        }
    }
    let ker_z = gf2_nullspace(&h_z, n);
    let ker_x = gf2_nullspace(&h_x, n);

    let mut x_span = h_x.clone();
    let mut x_basis = Vec::with_capacity(k);
    for v in ker_z {
        if !in_gf2_span(&x_span, &v) {
            x_span.push(v.clone());
            x_basis.push(v);
        }
    }
    let mut z_span = h_z.clone();
    let mut z_basis = Vec::with_capacity(k);
    for v in ker_x {
        if !in_gf2_span(&z_span, &v) {
            z_span.push(v.clone());
            z_basis.push(v);
        }
    }
    if x_basis.len() != k || z_basis.len() != k {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "CSS logical dimension mismatch: expected {k}, got ({}, {})",
                x_basis.len(),
                z_basis.len()
            ),
        });
    }

    let mut m_mat = vec![vec![0u8; k]; k];
    for i in 0..k {
        for j in 0..k {
            let mut dot = 0u8;
            for q in 0..n {
                dot ^= x_basis[i][q] & z_basis[j][q];
            }
            m_mat[i][j] = dot;
        }
    }
    let m_inv = gf2_invert(&m_mat)?;

    let mut lx = Vec::with_capacity(k);
    let mut lz = Vec::with_capacity(k);
    for i in 0..k {
        let mut op_x = PauliOp::identity(n);
        for (q, &xb) in x_basis[i].iter().enumerate().take(n) {
            if xb != 0 {
                op_x.set(q, PAULI_X);
            }
        }
        lx.push(op_x);

        let mut op_z = PauliOp::identity(n);
        for q in 0..n {
            let mut bit = 0u8;
            for (r, zb_row) in z_basis.iter().enumerate().take(k) {
                bit ^= m_inv[r][i] & zb_row[q];
            }
            if bit != 0 {
                op_z.set(q, PAULI_Z);
            }
        }
        lz.push(op_z);
    }
    Ok((lx, lz))
}

/// Derive `m` pairwise commuting Hermitian destabilizers paired with `indep_checks`
/// and commuting with all `logical_x` and `logical_z`.
pub(crate) fn derive_commuting_destabilizers(
    n: usize,
    indep_checks: &[PauliOp],
    logical_x: &[PauliOp],
    logical_z: &[PauliOp],
) -> Result<Vec<PauliOp>> {
    let m = indep_checks.len();
    let k = logical_x.len();
    let num_eqs = m + 2 * k;
    let cols = 2 * n;

    let mut a_mat = vec![vec![0u8; cols]; num_eqs];
    for (r, op) in indep_checks
        .iter()
        .chain(logical_x.iter())
        .chain(logical_z.iter())
        .enumerate()
    {
        for q in 0..n {
            let p = op.get(q);
            if p == PAULI_Z || p == PAULI_Y {
                a_mat[r][q] = 1;
            }
            if p == PAULI_X || p == PAULI_Y {
                a_mat[r][n + q] = 1;
            }
        }
    }

    let mut aug = vec![vec![0u8; cols + m]; num_eqs];
    for r in 0..num_eqs {
        aug[r][..cols].copy_from_slice(&a_mat[r]);
        if r < m {
            aug[r][cols + r] = 1;
        }
    }
    let mut piv_cols = Vec::with_capacity(num_eqs);
    let mut row = 0;
    for col in 0..cols {
        if row >= num_eqs {
            break;
        }
        let Some(p_row) = (row..num_eqs).find(|&r| aug[r][col] == 1) else {
            continue;
        };
        aug.swap(row, p_row);
        for r in 0..num_eqs {
            if r != row && aug[r][col] == 1 {
                let piv_row = aug[row].clone();
                for (dst, &src) in aug[r][col..(cols + m)]
                    .iter_mut()
                    .zip(&piv_row[col..(cols + m)])
                {
                    *dst ^= src;
                }
            }
        }
        piv_cols.push(col);
        row += 1;
    }
    if piv_cols.len() != num_eqs {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "symplectic constraint matrix not full rank ({} < {num_eqs})",
                piv_cols.len()
            ),
        });
    }

    let mut destabs = Vec::with_capacity(m);
    for a in 0..m {
        let mut vec_v = vec![0u8; cols];
        for (r, &pcol) in piv_cols.iter().enumerate() {
            vec_v[pcol] = aug[r][cols + a];
        }
        destabs.push(symp_vec_to_pauli(n, &vec_v));
    }

    for a in 0..m {
        for b in 0..a {
            if destabs[a].symplectic_inner(&destabs[b]) == 1 {
                destabs[a] = destabs[a].mul(&indep_checks[b]).without_phase();
            }
        }
    }
    Ok(destabs)
}

fn pauli_to_symp_vec(op: &PauliOp) -> Vec<u8> {
    let mut v = vec![0u8; 2 * op.n];
    for q in 0..op.n {
        let p = op.get(q);
        if p == PAULI_X || p == PAULI_Y {
            v[q] = 1;
        }
        if p == PAULI_Z || p == PAULI_Y {
            v[op.n + q] = 1;
        }
    }
    v
}

fn symp_vec_to_pauli(n: usize, v: &[u8]) -> PauliOp {
    let mut op = PauliOp::identity(n);
    for q in 0..n {
        let p = match (v[q], v[n + q]) {
            (0, 0) => PAULI_I,
            (1, 0) => PAULI_X,
            (1, 1) => PAULI_Y,
            (0, 1) => PAULI_Z,
            _ => PAULI_I,
        };
        op.set(q, p);
    }
    op
}

/// Basis for the right nullspace `{v in F_2^cols : A v = 0}`.
pub(crate) fn gf2_nullspace(rows: &[Vec<u8>], cols: usize) -> Vec<Vec<u8>> {
    let mut mat = rows.to_vec();
    let num_rows = mat.len();
    let mut piv_cols = Vec::new();
    let mut is_piv = vec![false; cols];
    let mut r = 0;
    for col in 0..cols {
        if r >= num_rows {
            break;
        }
        let Some(pr) = (r..num_rows).find(|&i| mat[i][col] == 1) else {
            continue;
        };
        mat.swap(r, pr);
        for i in 0..num_rows {
            if i != r && mat[i][col] == 1 {
                let piv_row = mat[r].clone();
                for (dst, &src) in mat[i][col..cols].iter_mut().zip(&piv_row[col..cols]) {
                    *dst ^= src;
                }
            }
        }
        piv_cols.push(col);
        is_piv[col] = true;
        r += 1;
    }

    let mut basis = Vec::new();
    for free in 0..cols {
        if is_piv[free] {
            continue;
        }
        let mut v = vec![0u8; cols];
        v[free] = 1;
        for (row_idx, &pcol) in piv_cols.iter().enumerate() {
            v[pcol] = mat[row_idx][free];
        }
        basis.push(v);
    }
    basis
}

pub(crate) fn in_gf2_span(rows: &[Vec<u8>], target: &[u8]) -> bool {
    let cols = target.len();
    let mut mat = rows.to_vec();
    let mut r = 0;
    for col in 0..cols {
        if r >= mat.len() {
            break;
        }
        let Some(pr) = (r..mat.len()).find(|&i| mat[i][col] == 1) else {
            continue;
        };
        mat.swap(r, pr);
        for i in (r + 1)..mat.len() {
            if mat[i][col] == 1 {
                let piv_row = mat[r].clone();
                for (dst, &src) in mat[i][col..cols].iter_mut().zip(&piv_row[col..cols]) {
                    *dst ^= src;
                }
            }
        }
        r += 1;
    }
    let mut rem = target.to_vec();
    for row in mat.iter().take(r) {
        if let Some(pcol) = row.iter().position(|&b| b == 1)
            && rem[pcol] == 1
        {
            for c in pcol..cols {
                rem[c] ^= row[c];
            }
        }
    }
    rem.iter().all(|&b| b == 0)
}

pub(crate) fn gf2_invert(mat: &[Vec<u8>]) -> Result<Vec<Vec<u8>>> {
    let n = mat.len();
    let mut aug = vec![vec![0u8; 2 * n]; n];
    for i in 0..n {
        aug[i][..n].copy_from_slice(&mat[i]);
        aug[i][n + i] = 1;
    }
    for col in 0..n {
        let Some(pr) = (col..n).find(|&r| aug[r][col] == 1) else {
            return Err(PrismError::InvalidParameter {
                message: "GF(2) matrix is singular".into(),
            });
        };
        aug.swap(col, pr);
        for r in 0..n {
            if r != col && aug[r][col] == 1 {
                let piv_row = aug[col].clone();
                for (dst, &src) in aug[r][col..(2 * n)].iter_mut().zip(&piv_row[col..(2 * n)]) {
                    *dst ^= src;
                }
            }
        }
    }
    Ok(aug.into_iter().map(|row| row[n..].to_vec()).collect())
}
