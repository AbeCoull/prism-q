//! Stabilizer code representation, canonical symplectic basis, built-in code families,
//! and `BpOsdDecoder` / `MatchingDecoder` integration.

use smallvec::SmallVec;

use super::pauli::{
    GaugeDecomposition, LogicalPauli, PAULI_MUL_OP, PAULI_X, PAULI_Y, PAULI_Z, PauliOp,
    derive_canonical_logicals, derive_commuting_destabilizers, pauli_anticommutes,
    select_independent_checks, validate_logicals,
};
use crate::error::{PrismError, Result};
use crate::qec::{BpOsdDecoder, BpOsdOptions, DetectorErrorModel, MatchingDecoder};
use crate::sim::compiled::{PackedShots, ShotLayout};

/// Stabilizer code `[[n, k, d]]` with canonical symplectic basis and sparse incidence.
#[derive(Debug, Clone)]
pub struct StabilizerCode {
    pub name: String,
    pub n: usize,
    pub k: usize,
    pub d: usize,
    /// Number of linearly independent checks `m = n - k`.
    pub m: usize,
    /// Total checks in the check set (`m_full >= m`).
    pub m_full: usize,
    /// Redundancy `r_over = m_full - m`.
    pub r_over: usize,
    /// All `m_full` Hermitian check generators.
    pub checks: Vec<PauliOp>,
    /// Indices into `checks` forming a linearly independent basis of length `m`.
    pub indep_indices: Vec<usize>,
    pub(crate) full_to_indep: Vec<Option<usize>>,
    pub(crate) redundant_deps: Vec<(usize, Vec<usize>)>,
    /// Pairwise commuting canonical Hermitian destabilizers paired with `indep_indices`.
    pub destabs: Vec<PauliOp>,
    /// Canonical Hermitian logical `X` generators.
    pub logical_x: Vec<PauliOp>,
    /// Canonical Hermitian logical `Z` generators.
    pub logical_z: Vec<PauliOp>,
    pub(crate) check_qubits: Vec<SmallVec<[(usize, u8); 8]>>,
    pub(crate) qubit_checks: Vec<SmallVec<[(usize, u8); 8]>>,
    pub(crate) check_signs: Vec<i8>,
    pub(crate) check_adj: Vec<Vec<usize>>,
    /// True when every check is strictly `X`-only or `Z`-only.
    pub is_css: bool,
}

impl StabilizerCode {
    /// Construct a stabilizer code from Hermitian checks and optional canonical logicals.
    pub fn new(
        name: impl Into<String>,
        n: usize,
        d: usize,
        checks: Vec<PauliOp>,
        explicit_logicals: Option<(Vec<PauliOp>, Vec<PauliOp>)>,
    ) -> Result<Self> {
        if n == 0 {
            return Err(PrismError::InvalidParameter {
                message: "stabilizer code must have n >= 1 qubits".into(),
            });
        }
        let m_full = checks.len();
        for (a, g) in checks.iter().enumerate() {
            if g.n != n {
                return Err(PrismError::InvalidParameter {
                    message: format!("check {a} has n={} qubits, expected {n}", g.n),
                });
            }
            if g.phase != 0 && g.phase != 2 {
                return Err(PrismError::InvalidParameter {
                    message: format!("check {a} is not Hermitian (phase={})", g.phase),
                });
            }
        }
        for a in 0..m_full {
            for b in (a + 1)..m_full {
                if !checks[a].commutes(&checks[b]) {
                    return Err(PrismError::InvalidParameter {
                        message: format!("checks {a} and {b} do not commute"),
                    });
                }
            }
        }

        let (indep_indices, redundant_deps) = select_independent_checks(n, &checks)?;
        let m = indep_indices.len();
        if m > n {
            return Err(PrismError::InvalidParameter {
                message: format!("independent check count {m} exceeds n={n}"),
            });
        }
        let k = n - m;
        if k > 64 {
            return Err(PrismError::InvalidParameter {
                message: format!("logical qubit count k={k} exceeds supported cap 64"),
            });
        }
        let r_over = m_full - m;

        for (red_idx, dep_pos) in &redundant_deps {
            let mut prod = PauliOp::identity(n);
            for &pos in dep_pos {
                prod.mul_assign(&checks[indep_indices[pos]]);
            }
            if prod != checks[*red_idx] {
                return Err(PrismError::InvalidParameter {
                    message: format!(
                        "redundant check {red_idx} does not equal +1 product of independent checks"
                    ),
                });
            }
        }

        let mut full_to_indep = vec![None; m_full];
        for (pos, &a) in indep_indices.iter().enumerate() {
            full_to_indep[a] = Some(pos);
        }

        let indep_checks: Vec<PauliOp> = indep_indices.iter().map(|&a| checks[a].clone()).collect();
        let is_css = checks.iter().all(|g| {
            let has_x = g.x.iter().any(|&w| w != 0);
            let has_z = g.z.iter().any(|&w| w != 0);
            !(has_x && has_z)
        });

        let (logical_x, logical_z) = if let Some((lx, lz)) = explicit_logicals {
            validate_logicals(n, k, &indep_checks, &lx, &lz)?;
            (lx, lz)
        } else {
            derive_canonical_logicals(n, k, &indep_checks, is_css)?
        };

        let destabs = derive_commuting_destabilizers(n, &indep_checks, &logical_x, &logical_z)?;

        let mut check_qubits = Vec::with_capacity(m_full);
        let mut qubit_checks: Vec<SmallVec<[(usize, u8); 8]>> = vec![SmallVec::new(); n];
        let mut check_signs = Vec::with_capacity(m_full);
        for (a, g) in checks.iter().enumerate() {
            let mut sup: SmallVec<[(usize, u8); 8]> = SmallVec::new();
            for (q, p) in g.support() {
                sup.push((q, p));
                qubit_checks[q].push((a, p));
            }
            check_qubits.push(sup);
            check_signs.push(g.hermitian_sign());
        }

        let mut check_adj = vec![Vec::<usize>::new(); m_full];
        for inc in &qubit_checks {
            for i in 0..inc.len() {
                for j in (i + 1)..inc.len() {
                    let a = inc[i].0;
                    let b = inc[j].0;
                    check_adj[a].push(b);
                    check_adj[b].push(a);
                }
            }
        }
        for adj in &mut check_adj {
            adj.sort_unstable();
            adj.dedup();
        }

        Ok(Self {
            name: name.into(),
            n,
            k,
            d,
            m,
            m_full,
            r_over,
            checks,
            indep_indices,
            full_to_indep,
            redundant_deps,
            destabs,
            logical_x,
            logical_z,
            check_qubits,
            qubit_checks,
            check_signs,
            check_adj,
            is_css,
        })
    }

    /// Construct the `[[5, 1, 3]]` Laflamme five-qubit non-CSS code.
    pub fn five_qubit() -> Result<Self> {
        let checks = vec![
            PauliOp::from_pauli_str("XZZXI")?,
            PauliOp::from_pauli_str("IXZZX")?,
            PauliOp::from_pauli_str("XIXZZ")?,
            PauliOp::from_pauli_str("ZXIXZ")?,
        ];
        let lx = vec![PauliOp::from_pauli_str("XXXXX")?];
        let lz = vec![PauliOp::from_pauli_str("ZZZZZ")?];
        Self::new("[[5,1,3]]", 5, 3, checks, Some((lx, lz)))
    }

    /// Construct the `[[7, 1, 3]]` Steane CSS code.
    pub fn steane() -> Result<Self> {
        let rows: [&[usize]; 3] = [&[3, 4, 5, 6], &[1, 2, 5, 6], &[0, 2, 4, 6]];
        let mut checks = Vec::with_capacity(6);
        for &r in &rows {
            let terms: Vec<(usize, u8)> = r.iter().map(|&q| (q, PAULI_X)).collect();
            checks.push(PauliOp::from_terms(7, &terms));
        }
        for &r in &rows {
            let terms: Vec<(usize, u8)> = r.iter().map(|&q| (q, PAULI_Z)).collect();
            checks.push(PauliOp::from_terms(7, &terms));
        }
        let lx = vec![PauliOp::from_pauli_str("XXXXXXX")?];
        let lz = vec![PauliOp::from_pauli_str("ZZZZZZZ")?];
        Self::new("[[7,1,3]]", 7, 3, checks, Some((lx, lz)))
    }

    /// Construct the `[[9, 1, 3]]` Shor nine-qubit CSS code.
    pub fn shor_9_1_3() -> Result<Self> {
        let checks = vec![
            PauliOp::from_pauli_str("ZZIIIIIII")?,
            PauliOp::from_pauli_str("IZZIIIIII")?,
            PauliOp::from_pauli_str("IIIZZIIII")?,
            PauliOp::from_pauli_str("IIIIZZIII")?,
            PauliOp::from_pauli_str("IIIIIIZZI")?,
            PauliOp::from_pauli_str("IIIIIIIZZ")?,
            PauliOp::from_pauli_str("XXXXXXIII")?,
            PauliOp::from_pauli_str("IIIXXXXXX")?,
        ];
        let lx = vec![PauliOp::from_pauli_str("ZZZZZZZZZ")?];
        let lz = vec![PauliOp::from_pauli_str("XXXXXXXXX")?];
        Self::new("[[9,1,3]]-Shor", 9, 3, checks, Some((lx, lz)))
    }

    /// Construct the rotated planar surface code `[[d^2, 1, d]]` for odd `d >= 3`.
    ///
    /// Qubit layout, stabilizer ordering (`X` plaquettes then `Z` plaquettes), and logical
    /// operators match [`CoherentSurfaceCode`](crate::qec::CoherentSurfaceCode) and
    /// [`MajoranaSurfaceOracle`](crate::qec::MajoranaSurfaceOracle).
    pub fn rotated_surface(d: usize) -> Result<Self> {
        if d < 3 || d.is_multiple_of(2) {
            return Err(PrismError::InvalidParameter {
                message: format!("rotated surface code distance must be odd >= 3, got {d}"),
            });
        }
        let n = d * d;
        let mut x_checks = Vec::new();
        let mut z_checks = Vec::new();
        for pr_idx in 0..=d {
            let pr = pr_idx as isize - 1;
            for pc_idx in 0..=d {
                let pc = pc_idx as isize - 1;
                let mut qubits = Vec::with_capacity(4);
                for dr in 0..=1isize {
                    for dc in 0..=1isize {
                        let r = pr + dr;
                        let c = pc + dc;
                        if r >= 0 && r < d as isize && c >= 0 && c < d as isize {
                            qubits.push((r as usize) * d + (c as usize));
                        }
                    }
                }
                let is_x = if pr >= 0 && pr < (d as isize - 1) && pc >= 0 && pc < (d as isize - 1) {
                    ((pr + pc) & 1) == 0
                } else {
                    (pr == -1 && pc >= 0 && pc < (d as isize - 1) && (pc & 1) == 1)
                        || (pr == (d as isize - 1)
                            && pc >= 0
                            && pc < (d as isize - 1)
                            && (pc & 1) == 0)
                };
                let is_z = if pr >= 0 && pr < (d as isize - 1) && pc >= 0 && pc < (d as isize - 1) {
                    ((pr + pc) & 1) == 1
                } else {
                    (pc == -1 && pr >= 0 && pr < (d as isize - 1) && (pr & 1) == 0)
                        || (pc == (d as isize - 1)
                            && pr >= 0
                            && pr < (d as isize - 1)
                            && (pr & 1) == 1)
                };
                if is_x {
                    let terms: Vec<(usize, u8)> = qubits.iter().map(|&q| (q, PAULI_X)).collect();
                    x_checks.push(PauliOp::from_terms(n, &terms));
                } else if is_z {
                    let terms: Vec<(usize, u8)> = qubits.iter().map(|&q| (q, PAULI_Z)).collect();
                    z_checks.push(PauliOp::from_terms(n, &terms));
                }
            }
        }
        let mut checks = x_checks;
        checks.extend(z_checks);
        let lx_terms: Vec<(usize, u8)> = (0..d).map(|r| (r * d, PAULI_X)).collect();
        let lz_terms: Vec<(usize, u8)> = (0..d).map(|c| (c, PAULI_Z)).collect();
        let lx = vec![PauliOp::from_terms(n, &lx_terms)];
        let lz = vec![PauliOp::from_terms(n, &lz_terms)];
        Self::new(format!("surface-d{d}"), n, d, checks, Some((lx, lz)))
    }

    /// Construct a Bivariate Bicycle CSS code on `Z_ell x Z_m` (`n = 2 * ell * m`).
    ///
    /// Polynomial terms `(a, b)` represent `x^a y^b` in `H_X = [A | B]` and
    /// `H_Z = [B^T | A^T]`, retaining all `2 * ell * m` symmetric checks.
    pub fn bivariate_bicycle(
        name: impl Into<String>,
        ell: usize,
        m_dim: usize,
        a_terms: &[(usize, usize)],
        b_terms: &[(usize, usize)],
        d_hint: usize,
    ) -> Result<Self> {
        let block = ell * m_dim;
        let n = 2 * block;
        let idx = |i: usize, j: usize| (i % ell) * m_dim + (j % m_dim);
        let mut checks = Vec::with_capacity(n);

        for i in 0..ell {
            for j in 0..m_dim {
                let mut terms = Vec::with_capacity(a_terms.len() + b_terms.len());
                for &(da, db) in a_terms {
                    terms.push((idx(i + da, j + db), PAULI_X));
                }
                for &(da, db) in b_terms {
                    terms.push((block + idx(i + da, j + db), PAULI_X));
                }
                checks.push(PauliOp::from_terms(n, &terms));
            }
        }
        for i in 0..ell {
            for j in 0..m_dim {
                let mut terms = Vec::with_capacity(a_terms.len() + b_terms.len());
                for &(da, db) in b_terms {
                    let ni = (i + ell - (da % ell)) % ell;
                    let nj = (j + m_dim - (db % m_dim)) % m_dim;
                    terms.push((idx(ni, nj), PAULI_Z));
                }
                for &(da, db) in a_terms {
                    let ni = (i + ell - (da % ell)) % ell;
                    let nj = (j + m_dim - (db % m_dim)) % m_dim;
                    terms.push((block + idx(ni, nj), PAULI_Z));
                }
                checks.push(PauliOp::from_terms(n, &terms));
            }
        }

        Self::new(name, n, d_hint, checks, None)
    }

    /// Construct the non-planar `[[18, 4, 4]]` bivariate bicycle code (`ell = 3, m = 3`).
    pub fn bb_18_4_4() -> Result<Self> {
        Self::bivariate_bicycle(
            "[[18,4,4]]-BB",
            3,
            3,
            &[(0, 0), (1, 0), (1, 1)],
            &[(0, 0), (0, 1), (1, 1)],
            4,
        )
    }

    /// Return torus nearest-neighbor crosstalk edges for a BB code on `Z_ell x Z_m`.
    pub fn bb_crosstalk_edges(ell: usize, m_dim: usize) -> Vec<(usize, usize)> {
        let block = ell * m_dim;
        let idx = |i: usize, j: usize| (i % ell) * m_dim + (j % m_dim);
        let mut edges = Vec::with_capacity(4 * block);
        for b in 0..2 {
            let off = b * block;
            for i in 0..ell {
                for j in 0..m_dim {
                    let u = off + idx(i, j);
                    let v1 = off + idx(i + 1, j);
                    let v2 = off + idx(i, j + 1);
                    if u != v1 {
                        edges.push((u.min(v1), u.max(v1)));
                    }
                    if u != v2 {
                        edges.push((u.min(v2), u.max(v2)));
                    }
                }
            }
        }
        edges.sort_unstable();
        edges.dedup();
        edges
    }

    /// Return 2D grid nearest-neighbor crosstalk edges for a distance-`d` rotated surface code.
    pub fn surface_crosstalk_edges(d: usize) -> Vec<(usize, usize)> {
        let mut edges = Vec::with_capacity(2 * d * (d - 1));
        for r in 0..d {
            for c in 0..d {
                let u = r * d + c;
                if c + 1 < d {
                    edges.push((u, u + 1));
                }
                if r + 1 < d {
                    edges.push((u, u + d));
                }
            }
        }
        edges
    }

    /// Compute the full `m_full`-bit syndrome of `op`.
    pub fn syndrome_full(&self, op: &PauliOp) -> Vec<u8> {
        let mut s = vec![0u8; self.m_full];
        for (a, g) in self.checks.iter().enumerate() {
            s[a] = op.symplectic_inner(g);
        }
        s
    }

    /// Compute the full `m_full`-bit syndrome from per-qubit Pauli indices `paulis[0..n]`.
    pub fn syndrome_from_slice(&self, paulis: &[u8]) -> Vec<u8> {
        let mut s = vec![0u8; self.m_full];
        for (a, qs) in self.check_qubits.iter().enumerate() {
            let mut par = 0u8;
            for &(q, cp) in qs {
                par ^= pauli_anticommutes(paulis[q], cp);
            }
            s[a] = par;
        }
        s
    }

    /// Check whether `s_full` satisfies every redundant check parity constraint.
    pub fn is_valid_syndrome(&self, s_full: &[u8]) -> bool {
        if s_full.len() != self.m_full {
            return false;
        }
        for (red_idx, dep_pos) in &self.redundant_deps {
            let mut par = 0u8;
            for &pos in dep_pos {
                par ^= s_full[self.indep_indices[pos]] & 1;
            }
            if (s_full[*red_idx] & 1) != par {
                return false;
            }
        }
        true
    }

    /// Construct the canonical destabilizer `D(s) = prod_r destabs[r]^{s[indep[r]]}`.
    pub fn canonical_destabilizer(&self, s_full: &[u8]) -> PauliOp {
        let mut d = PauliOp::identity(self.n);
        for (r, &a) in self.indep_indices.iter().enumerate() {
            if (s_full[a] & 1) != 0 {
                d.mul_assign(&self.destabs[r]);
            }
        }
        d
    }

    /// Construct the canonical physical Hermitian Pauli representing `logical`.
    pub fn logical_pauli_op(&self, logical: LogicalPauli) -> PauliOp {
        let mut op = PauliOp::identity(self.n);
        for l in 0..self.k {
            let has_x = ((logical.x_bits >> l) & 1) != 0;
            let has_z = ((logical.z_bits >> l) & 1) != 0;
            if has_x {
                op.mul_assign(&self.logical_x[l]);
            }
            if has_z {
                op.mul_assign(&self.logical_z[l]);
            }
            if has_x && has_z {
                op.phase = (op.phase + 1) & 3;
            }
        }
        op
    }

    /// Decompose `e_star` into `D(sigma(e_star)) = i^{omega_phase} * g(alpha) * bar_L * e_star`.
    pub(crate) fn decompose_witness(&self, e_star: &PauliOp) -> GaugeDecomposition {
        let syndrome_full = self.syndrome_full(e_star);
        let d_s = self.canonical_destabilizer(&syndrome_full);
        let r_op = d_s.mul(e_star);

        let mut x_bits = 0u64;
        let mut z_bits = 0u64;
        for l in 0..self.k {
            if r_op.symplectic_inner(&self.logical_z[l]) != 0 {
                x_bits |= 1u64 << l;
            }
            if r_op.symplectic_inner(&self.logical_x[l]) != 0 {
                z_bits |= 1u64 << l;
            }
        }
        let logical = LogicalPauli::new(x_bits, z_bits);

        let mut alpha_indep = vec![0u8; self.m];
        for (pos, destab) in self.destabs.iter().enumerate() {
            alpha_indep[pos] = r_op.symplectic_inner(destab);
        }

        let mut rhs = PauliOp::identity(self.n);
        for (pos, &bit) in alpha_indep.iter().enumerate() {
            if bit != 0 {
                rhs.mul_assign(&self.checks[self.indep_indices[pos]]);
            }
        }
        rhs.mul_assign(&self.logical_pauli_op(logical));
        rhs.mul_assign(e_star);
        debug_assert_eq!(rhs.x, d_s.x);
        debug_assert_eq!(rhs.z, d_s.z);
        let omega_phase = (d_s.phase + 4 - rhs.phase) & 3;

        GaugeDecomposition {
            syndrome_full,
            alpha_indep,
            logical,
            omega_phase,
        }
    }

    /// Return the logical class of a normalizer operator commuting with all checks.
    pub(crate) fn normalizer_logical_class(&self, op: &PauliOp) -> LogicalPauli {
        let mut x_bits = 0u64;
        let mut z_bits = 0u64;
        for l in 0..self.k {
            if op.symplectic_inner(&self.logical_z[l]) != 0 {
                x_bits |= 1u64 << l;
            }
            if op.symplectic_inner(&self.logical_x[l]) != 0 {
                z_bits |= 1u64 << l;
            }
        }
        LogicalPauli::new(x_bits, z_bits)
    }

    /// Build a reusable [`CodeBpOsdDecoder`] over this code's check matrix.
    pub fn build_bposd_decoder(
        &self,
        p_x: f64,
        p_y: f64,
        p_z: f64,
        options: BpOsdOptions,
    ) -> Result<CodeBpOsdDecoder> {
        CodeBpOsdDecoder::new(self, p_x, p_y, p_z, options)
    }

    /// Build a [`MatchingDecoder`] for a CSS surface code's `X` or `Z` sector.
    pub fn build_surface_matching_decoder(
        &self,
        for_z_errors: bool,
        p_phys: f64,
    ) -> Result<MatchingDecoder> {
        if !self.is_css {
            return Err(PrismError::InvalidParameter {
                message: "matching decoder requires a CSS surface code".into(),
            });
        }
        let target_pauli = if for_z_errors { PAULI_X } else { PAULI_Z };
        let relevant_checks: Vec<usize> = self
            .checks
            .iter()
            .enumerate()
            .filter(|(_, g)| g.support().iter().all(|&(_, p)| p == target_pauli))
            .map(|(a, _)| a)
            .collect();
        let mut check_to_det = vec![None; self.m_full];
        for (d_idx, &a) in relevant_checks.iter().enumerate() {
            check_to_det[a] = Some(d_idx);
        }
        let mut dem_text = String::new();
        for q in 0..self.n {
            let mut dets = Vec::new();
            for &(a, _) in &self.qubit_checks[q] {
                if let Some(d_idx) = check_to_det[a] {
                    dets.push(d_idx);
                }
            }
            if dets.is_empty() {
                continue;
            }
            dem_text.push_str(&format!("error({p_phys:.8})"));
            for d_idx in dets {
                dem_text.push_str(&format!(" D{d_idx}"));
            }
            dem_text.push_str(&format!(" L{q}\n"));
        }
        let dem = DetectorErrorModel::from_text(&dem_text)?;
        MatchingDecoder::from_model(&dem)
    }
}

/// Reusable `BpOsdDecoder` wrapper returning physical recovery [`PauliOp`] operators.
#[derive(Debug, Clone)]
pub struct CodeBpOsdDecoder {
    n: usize,
    m_full: usize,
    col_info: Vec<(usize, u8)>,
    decoder: BpOsdDecoder,
}

impl CodeBpOsdDecoder {
    /// Compile a `BpOsdDecoder` for `code` with single-qubit Pauli prior `(p_x, p_y, p_z)`.
    pub fn new(
        code: &StabilizerCode,
        p_x: f64,
        p_y: f64,
        p_z: f64,
        options: BpOsdOptions,
    ) -> Result<Self> {
        let p_x = p_x.clamp(1e-6, 0.45);
        let p_y = p_y.clamp(1e-6, 0.45);
        let p_z = p_z.clamp(1e-6, 0.45);
        let probs = [0.0, p_x, p_y, p_z];

        let mut col_info = Vec::new();
        let mut dem_text = String::new();

        for q in 0..code.n {
            for p in [PAULI_X, PAULI_Y, PAULI_Z] {
                let mut dets: Vec<usize> = Vec::new();
                for &(a, cp) in &code.qubit_checks[q] {
                    if pauli_anticommutes(p, cp) != 0 {
                        dets.push(a);
                    }
                }
                if dets.is_empty() {
                    continue;
                }
                dets.sort_unstable();
                let col_idx = col_info.len();
                col_info.push((q, p));

                let prob = probs[p as usize];
                dem_text.push_str(&format!("error({prob:.8})"));
                for d_idx in &dets {
                    dem_text.push_str(&format!(" D{d_idx}"));
                }
                dem_text.push_str(&format!(" L{col_idx}\n"));
            }
        }
        for a in 0..code.m_full {
            dem_text.push_str(&format!("detector D{a}\n"));
        }

        let model = DetectorErrorModel::from_text(&dem_text)?;
        let decoder = BpOsdDecoder::with_options(&model, options)?;

        Ok(Self {
            n: code.n,
            m_full: code.m_full,
            col_info,
            decoder,
        })
    }

    /// Decode one full `m_full`-bit syndrome into a physical recovery [`PauliOp`].
    pub fn decode_syndrome(&self, s_full: &[u8]) -> Result<PauliOp> {
        let mut words = vec![0u64; self.m_full.div_ceil(64)];
        for (a, &bit) in s_full.iter().enumerate() {
            if (bit & 1) != 0 {
                words[a / 64] |= 1u64 << (a % 64);
            }
        }
        let packed = PackedShots::from_shot_major(words, 1, self.m_full);
        let decoded = self.decoder.decode_packed(&packed)?;
        Ok(self.unpack_recovery_shot(&decoded, 0))
    }

    /// Decode a batch of full syndromes in parallel.
    pub fn decode_batch(&self, syndromes: &[Vec<u8>]) -> Result<Vec<PauliOp>> {
        let shots = syndromes.len();
        if shots == 0 {
            return Ok(Vec::new());
        }
        let row_words = self.m_full.div_ceil(64);
        let mut data = vec![0u64; shots * row_words];
        for (shot, s_full) in syndromes.iter().enumerate() {
            let base = shot * row_words;
            for (a, &bit) in s_full.iter().enumerate() {
                if (bit & 1) != 0 {
                    data[base + a / 64] |= 1u64 << (a % 64);
                }
            }
        }
        let packed = PackedShots::from_shot_major(data, shots, self.m_full);
        let decoded = self.decoder.decode_packed(&packed)?;
        let mut out = Vec::with_capacity(shots);
        for shot in 0..shots {
            out.push(self.unpack_recovery_shot(&decoded, shot));
        }
        Ok(out)
    }

    fn unpack_recovery_shot(&self, decoded: &PackedShots, shot: usize) -> PauliOp {
        let mut op = PauliOp::identity(self.n);
        let num_obs = decoded.num_measurements();
        let raw = decoded.raw_data();
        match decoded.layout() {
            ShotLayout::ShotMajor => {
                let row_words = num_obs.div_ceil(64);
                let row = &raw[shot * row_words..(shot + 1) * row_words];
                for (w, &word) in row.iter().enumerate() {
                    let mut bits = word;
                    while bits != 0 {
                        let b = bits.trailing_zeros() as usize;
                        let col = w * 64 + b;
                        if col < self.col_info.len() {
                            let (q, p) = self.col_info[col];
                            let cur = op.get(q);
                            op.set(q, PAULI_MUL_OP[cur as usize][p as usize]);
                        }
                        bits &= bits - 1;
                    }
                }
            }
            _ => {
                let s_words = decoded.num_shots().div_ceil(64);
                let sw = shot / 64;
                let smask = 1u64 << (shot % 64);
                for (col, &(q, p)) in self.col_info.iter().enumerate() {
                    if col < num_obs && (raw[col * s_words + sw] & smask) != 0 {
                        let cur = op.get(q);
                        op.set(q, PAULI_MUL_OP[cur as usize][p as usize]);
                    }
                }
            }
        }
        op
    }
}
