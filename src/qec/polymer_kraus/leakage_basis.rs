//! Single-qutrit `SU(3)` unitaries, qutrit round noise, and the exact Rank-1 Symplectic
//! Defect sector basis (`LeakageSectorBasis`) for leaked subsets `|Lambda| < d`.

use num_complex::Complex64;
use smallvec::SmallVec;

use super::code::StabilizerCode;
use super::noise::{CoherentRoundNoise, CrosstalkBond, UrsellConfig, unitary_rz_ry_rx};
use super::pauli::{I_POW, PAULI_I, PAULI_X, PAULI_Y, PAULI_Z, PauliOp};
use super::qutrit_oracle::apply_pauli_op_to_sv;
use super::topology::PolymerTopology;
use crate::error::{PrismError, Result};

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);

/// Single-qutrit unitary `U in SU(3)` in basis `{|0>, |1>, |2>}`.
#[derive(Debug, Clone, Copy)]
pub struct QutritUnitary {
    pub mat: [[Complex64; 3]; 3],
}

impl QutritUnitary {
    /// Construct the `3x3` identity unitary.
    pub fn identity() -> Self {
        Self {
            mat: [[ONE, ZERO, ZERO], [ZERO, ONE, ZERO], [ZERO, ZERO, ONE]],
        }
    }

    /// Construct a 3-axis qubit rotation followed by coherent DRAG `|1> <-> |2>` leakage
    /// `exp(-i eta/2 (e^{i zeta} |2><1| + h.c.))` and `|2>` phase `exp(i delta_2)`.
    pub fn drag_3axis(rx: f64, ry: f64, rz: f64, eta: f64, zeta: f64, delta_2: f64) -> Self {
        Self::from_comp_and_drag(unitary_rz_ry_rx(rx, ry, rz), eta, zeta, delta_2)
    }

    /// Lift a `2x2` qubit unitary into `SU(3)` followed by coherent DRAG leakage.
    pub fn from_comp_and_drag(q2: [[Complex64; 2]; 2], eta: f64, zeta: f64, delta_2: f64) -> Self {
        let e2 = Complex64::new(delta_2.cos(), delta_2.sin());
        let u_q = [
            [q2[0][0], q2[0][1], ZERO],
            [q2[1][0], q2[1][1], ZERO],
            [ZERO, ZERO, e2],
        ];
        let c = (0.5 * eta).cos();
        let s = (0.5 * eta).sin();
        let ez_p = Complex64::new(zeta.cos(), zeta.sin());
        let ez_m = Complex64::new(zeta.cos(), -zeta.sin());
        let drag = [
            [ONE, ZERO, ZERO],
            [ZERO, Complex64::new(c, 0.0), Complex64::new(0.0, -s) * ez_m],
            [ZERO, Complex64::new(0.0, -s) * ez_p, Complex64::new(c, 0.0)],
        ];
        Self {
            mat: mat3_mul(&drag, &u_q),
        }
    }

    /// Return the computational `2x2` block `Q U Q`.
    #[inline]
    pub fn comp_block(&self) -> [[Complex64; 2]; 2] {
        [
            [self.mat[0][0], self.mat[0][1]],
            [self.mat[1][0], self.mat[1][1]],
        ]
    }

    /// Return the seepage column `Q U |2>`.
    #[inline]
    pub fn seep_col(&self) -> [Complex64; 2] {
        [self.mat[0][2], self.mat[1][2]]
    }

    /// Return the leakage row `<2| U Q`.
    #[inline]
    pub fn leak_row(&self) -> [Complex64; 2] {
        [self.mat[2][0], self.mat[2][1]]
    }

    /// Return the stay-leaked scalar `<2| U |2>`.
    #[inline]
    pub fn stay_scalar(&self) -> Complex64 {
        self.mat[2][2]
    }
}

fn mat3_mul(a: &[[Complex64; 3]; 3], b: &[[Complex64; 3]; 3]) -> [[Complex64; 3]; 3] {
    let mut out = [[ZERO; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            let mut s = ZERO;
            for k in 0..3 {
                s += a[r][k] * b[k][c];
            }
            out[r][c] = s;
        }
    }
    out
}

/// Coherent qutrit noise for one QEC round: per-qutrit `SU(3)` unitaries, computational
/// crosstalk bonds, per-check `|2>` dispersive phases, and check measurement schedule.
#[derive(Debug, Clone)]
pub struct QutritRoundNoise {
    pub qutrit_unitaries: Vec<QutritUnitary>,
    pub bonds: Vec<CrosstalkBond>,
    pub(crate) dispersive_phases: Vec<SmallVec<[f64; 8]>>,
    /// Schedule order of independent check indices applied sequentially.
    pub schedule: Vec<usize>,
}

impl QutritRoundNoise {
    /// Build uniform 3-axis coherent + DRAG leakage + `ZZ` crosstalk + dispersive phase `varphi`.
    #[allow(clippy::too_many_arguments)]
    pub fn uniform(
        code: &StabilizerCode,
        rx: f64,
        ry: f64,
        rz: f64,
        eta: f64,
        zeta: f64,
        delta_2: f64,
        zz_edges: &[(usize, usize)],
        phi_zz: f64,
        varphi: f64,
    ) -> Self {
        let u = QutritUnitary::drag_3axis(rx, ry, rz, eta, zeta, delta_2);
        let qutrit_unitaries = vec![u; code.n];
        let bonds = if phi_zz.abs() > 0.0 {
            zz_edges
                .iter()
                .map(|&(u_q, v_q)| CrosstalkBond::zz(u_q, v_q, phi_zz))
                .collect()
        } else {
            Vec::new()
        };
        let dispersive_phases = code
            .check_qubits
            .iter()
            .map(|qs| smallvec::smallvec![varphi; qs.len()])
            .collect();
        let schedule = code.indep_indices.clone();
        Self {
            qutrit_unitaries,
            bonds,
            dispersive_phases,
            schedule,
        }
    }

    /// Lift a [`CoherentRoundNoise`] into qutrit form with DRAG angle `eta` and `|2>`
    /// dispersive check phase `varphi`.
    pub fn from_coherent_drag(
        code: &StabilizerCode,
        noise: &CoherentRoundNoise,
        eta: f64,
        varphi: f64,
    ) -> Self {
        let qutrit_unitaries: Vec<QutritUnitary> = (0..code.n)
            .map(|q| QutritUnitary::from_comp_and_drag(noise.matrix_2x2(q), eta, 0.0, 0.0))
            .collect();
        let dispersive_phases = code
            .check_qubits
            .iter()
            .map(|qs| smallvec::smallvec![varphi; qs.len()])
            .collect();
        Self {
            qutrit_unitaries,
            bonds: noise.bonds.clone(),
            dispersive_phases,
            schedule: code.indep_indices.clone(),
        }
    }

    /// Extract the computational-subspace [`CoherentRoundNoise`] for the empty leakage sector.
    pub fn computational_noise(&self) -> CoherentRoundNoise {
        let mats: Vec<[[Complex64; 2]; 2]> = self
            .qutrit_unitaries
            .iter()
            .map(|u| u.comp_block())
            .collect();
        CoherentRoundNoise::from_matrices(&mats, self.bonds.clone())
    }

    /// Return the dispersive phase factor `check_sign[a] * prod_{j in supp(g_a) cap lambda} e^{i varphi}`.
    pub(crate) fn check_leak_phase(
        &self,
        code: &StabilizerCode,
        check_a: usize,
        lambda: &[usize],
    ) -> Complex64 {
        let mut total_ang = 0.0f64;
        for (idx, &(q, _)) in code.check_qubits[check_a].iter().enumerate() {
            if lambda.binary_search(&q).is_ok() {
                total_ang += self.dispersive_phases[check_a][idx];
            }
        }
        let s = code.check_signs[check_a] as f64;
        Complex64::new(s * total_ang.cos(), s * total_ang.sin())
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct TouchedCheckDecomp {
    pub check_idx: usize,
    pub sup_mask: u64,
    pub gx_mask: u64,
    pub gz_mask: u64,
    pub xi_phase: u8,
}

/// Exact Rank-1 Symplectic Defect decomposition for a leaked subset `Lambda` (`|Lambda| < d`).
#[derive(Debug, Clone)]
pub struct LeakageSectorBasis {
    pub lambda: Vec<usize>,
    pub un_lambda: Vec<usize>,
    pub(crate) full_to_reduced: Vec<Option<usize>>,
    pub untouched_checks: Vec<usize>,
    pub touched_checks: Vec<usize>,
    /// Gauge qubit count `r_g = |Lambda|`.
    pub r_g: usize,
    /// Commuting super-stabilizer count `r_c = |T(Lambda)| - 2|Lambda|`.
    pub r_c: usize,
    /// Local active fiber dimension `2^{r_g + r_c}`.
    pub fiber_dim: usize,
    pub(crate) reduced_code: StabilizerCode,
    pub(crate) reduced_topo: PolymerTopology,
    pub(crate) touched_decomp: Vec<TouchedCheckDecomp>,
    pub(crate) bell_state: Vec<Complex64>,
    pub max_cluster_size: usize,
}

impl LeakageSectorBasis {
    /// Construct the Rank-1 Symplectic Defect basis for leaked subset `lambda_in` (`|lambda| < d`).
    pub fn build(
        code: &StabilizerCode,
        lambda_in: &[usize],
        bonds: &[CrosstalkBond],
        config: &UrsellConfig,
    ) -> Result<Self> {
        let mut lambda = lambda_in.to_vec();
        lambda.sort_unstable();
        lambda.dedup();
        let r_g = lambda.len();
        if r_g == 0 {
            return Err(PrismError::InvalidParameter {
                message: "LeakageSectorBasis requires non-empty lambda".into(),
            });
        }
        if r_g >= code.d {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "leaked subset size {} >= code distance {} violates erasure rank",
                    r_g, code.d
                ),
            });
        }

        let n = code.n;
        let mut full_to_reduced = vec![None; n];
        let mut un_lambda = Vec::with_capacity(n - r_g);
        for (q, slot) in full_to_reduced.iter_mut().enumerate().take(n) {
            if lambda.binary_search(&q).is_err() {
                *slot = Some(un_lambda.len());
                un_lambda.push(q);
            }
        }
        let n_red = un_lambda.len();

        let mut untouched_checks = Vec::new();
        let mut touched_checks = Vec::new();
        for &a in &code.indep_indices {
            let touches = code.check_qubits[a]
                .iter()
                .any(|&(q, _)| lambda.binary_search(&q).is_ok());
            if touches {
                touched_checks.push(a);
            } else {
                untouched_checks.push(a);
            }
        }
        let r_t = touched_checks.len();
        if r_t < 2 * r_g {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "touched checks count {r_t} < 2|Lambda| = {}; code distance check failed",
                    2 * r_g
                ),
            });
        }

        let restrict_op = |op: &PauliOp| -> PauliOp {
            let mut r = PauliOp::identity(n_red);
            r.phase = op.phase;
            for (q, p) in op.support() {
                if let Some(rq) = full_to_reduced[q] {
                    r.set(rq, p);
                }
            }
            r
        };

        let mut pool: Vec<(PauliOp, PauliOp)> = touched_checks
            .iter()
            .map(|&a| {
                let full_g = code.checks[a].clone();
                let mut rest = restrict_op(&full_g);
                rest.phase = 0;
                (full_g, rest)
            })
            .collect();

        let mut gauge_x_full: Vec<PauliOp> = Vec::with_capacity(r_g);
        let mut gauge_z_full: Vec<PauliOp> = Vec::with_capacity(r_g);
        let mut gauge_x_red: Vec<PauliOp> = Vec::with_capacity(r_g);
        let mut gauge_z_red: Vec<PauliOp> = Vec::with_capacity(r_g);

        while let Some((i, j)) = find_anticommuting_pair(&pool) {
            let (full_b, red_b) = pool.remove(j);
            let (full_a, red_a) = pool.remove(i);
            for (fc, rc) in &mut pool {
                if rc.symplectic_inner(&red_b) == 1 {
                    *fc = fc.mul(&full_a);
                    *rc = rc.mul(&red_a).without_phase();
                }
                if rc.symplectic_inner(&red_a) == 1 {
                    *fc = fc.mul(&full_b);
                    *rc = rc.mul(&red_b).without_phase();
                }
            }
            gauge_x_full.push(full_a);
            gauge_z_full.push(full_b);
            gauge_x_red.push(red_a);
            gauge_z_red.push(red_b);
        }

        if gauge_x_red.len() != r_g {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "symplectic defect rank mismatch: expected 2|Lambda|={}, got {}",
                    2 * r_g,
                    2 * gauge_x_red.len()
                ),
            });
        }
        let r_c = pool.len();
        debug_assert_eq!(r_c, r_t - 2 * r_g);

        let mut sup_red: Vec<PauliOp> = Vec::with_capacity(r_c);
        for (fc, _rc) in &pool {
            debug_assert!(
                lambda.iter().all(|&q| fc.get(q) == PAULI_I),
                "super-stabilizer must act as I on Lambda"
            );
            sup_red.push(restrict_op(fc));
        }

        let touched_decomp = decompose_touched_checks(
            code,
            &touched_checks,
            &full_to_reduced,
            n_red,
            &sup_red,
            &gauge_x_red,
            &gauge_z_red,
        )?;

        let (clean_lx, clean_lz) =
            clean_logicals_off_lambda(code, &lambda, &full_to_reduced, n_red)?;

        let mut red_checks = Vec::with_capacity(untouched_checks.len() + r_c);
        for &a in &untouched_checks {
            red_checks.push(restrict_op(&code.checks[a]));
        }
        for s_op in &sup_red {
            red_checks.push(s_op.clone());
        }
        let mut red_lx = clean_lx;
        red_lx.extend(gauge_x_red.iter().cloned());
        let mut red_lz = clean_lz;
        red_lz.extend(gauge_z_red.iter().cloned());

        let reduced_code = StabilizerCode::new(
            format!("{}-leak{r_g}", code.name),
            n_red,
            code.d.saturating_sub(r_g).max(1),
            red_checks,
            Some((red_lx, red_lz)),
        )?;

        let red_bonds: Vec<CrosstalkBond> = bonds
            .iter()
            .filter_map(|b| {
                let ru = full_to_reduced[b.u]?;
                let rv = full_to_reduced[b.v]?;
                Some(CrosstalkBond::new(ru, rv, b.pauli_u, b.pauli_v, b.phi))
            })
            .collect();
        let reduced_topo = PolymerTopology::build(
            &reduced_code,
            &red_bonds,
            config.k_max_chk,
            config.k_max_bond,
            config.r_max,
        );

        let bell_state = build_bell_state(&lambda, &gauge_x_full, &gauge_z_full)?;
        let max_cluster_size = compute_max_leak_cluster(code, &lambda);

        Ok(Self {
            lambda,
            un_lambda,
            full_to_reduced,
            untouched_checks,
            touched_checks,
            r_g,
            r_c,
            fiber_dim: 1usize << (r_g + r_c),
            reduced_code,
            reduced_topo,
            touched_decomp,
            bell_state,
            max_cluster_size,
        })
    }

    /// Build the schedule-ordered local touched-check measurement matrix of shape
    /// `fiber_dim x fiber_dim` on `H_sup (x) H_gauge`.
    pub(crate) fn build_local_measurement_matrix(
        &self,
        code: &StabilizerCode,
        noise: &QutritRoundNoise,
        s_full: &[u8],
    ) -> Vec<Complex64> {
        let dim = self.fiber_dim;
        let mut mat = vec![ZERO; dim * dim];
        for i in 0..dim {
            mat[i * dim + i] = ONE;
        }
        let mut next = vec![ZERO; dim * dim];

        for &a in &noise.schedule {
            let Some(decomp) = self.touched_decomp.iter().find(|d| d.check_idx == a) else {
                continue;
            };
            let s_bit = s_full[a] & 1;
            let sign = if s_bit == 0 { 1.0 } else { -1.0 };
            let phi_a = noise.check_leak_phase(code, a, &self.lambda);
            let coeff = phi_a * I_POW[(decomp.xi_phase & 3) as usize] * sign;

            let y_phase = I_POW[((decomp.gx_mask & decomp.gz_mask).count_ones() & 3) as usize];
            let base_c = coeff * y_phase;

            next.fill(ZERO);
            for col in 0..dim {
                for row in 0..dim {
                    let v = mat[row * dim + col];
                    if v == ZERO {
                        continue;
                    }
                    next[row * dim + col] += v * 0.5;
                    let z = (row >> self.r_g) as u64;
                    let g = (row & ((1usize << self.r_g) - 1)) as u64;
                    let sign_odd = ((z & decomp.sup_mask).count_ones()
                        + (g & decomp.gz_mask).count_ones())
                        & 1
                        != 0;
                    let out_g = (g ^ decomp.gx_mask) as usize;
                    let out_row = ((z as usize) << self.r_g) | out_g;
                    let term = v * base_c * 0.5;
                    if sign_odd {
                        next[out_row * dim + col] -= term;
                    } else {
                        next[out_row * dim + col] += term;
                    }
                }
            }
            std::mem::swap(&mut mat, &mut next);
        }

        mat
    }
}

/// Size of the largest connected component of leaked qubits (adjacent via shared checks).
pub(crate) fn compute_max_leak_cluster(code: &StabilizerCode, lambda: &[usize]) -> usize {
    if lambda.is_empty() {
        return 0;
    }
    let k = lambda.len();
    let mut visited = vec![false; k];
    let mut best = 0usize;
    for i in 0..k {
        if visited[i] {
            continue;
        }
        let mut stack = vec![i];
        visited[i] = true;
        let mut size = 0usize;
        while let Some(u) = stack.pop() {
            size += 1;
            let qu = lambda[u];
            for (v, &qv) in lambda.iter().enumerate() {
                if !visited[v] && qubits_share_check(code, qu, qv) {
                    visited[v] = true;
                    stack.push(v);
                }
            }
        }
        best = best.max(size);
    }
    best
}

fn qubits_share_check(code: &StabilizerCode, q1: usize, q2: usize) -> bool {
    for &(a, _) in &code.qubit_checks[q1] {
        if code.qubit_checks[q2].iter().any(|&(b, _)| b == a) {
            return true;
        }
    }
    false
}

fn find_anticommuting_pair(pool: &[(PauliOp, PauliOp)]) -> Option<(usize, usize)> {
    for i in 0..pool.len() {
        for j in (i + 1)..pool.len() {
            if pool[i].1.symplectic_inner(&pool[j].1) == 1 {
                return Some((i, j));
            }
        }
    }
    None
}

fn decompose_touched_checks(
    code: &StabilizerCode,
    touched_checks: &[usize],
    full_to_reduced: &[Option<usize>],
    n_red: usize,
    sup_red: &[PauliOp],
    gauge_x_red: &[PauliOp],
    gauge_z_red: &[PauliOp],
) -> Result<Vec<TouchedCheckDecomp>> {
    let r_c = sup_red.len();
    let r_g = gauge_x_red.len();
    let basis_len = r_c + 2 * r_g;
    let cols = 2 * n_red;

    let mut basis_ops: Vec<&PauliOp> = Vec::with_capacity(basis_len);
    for op in sup_red {
        basis_ops.push(op);
    }
    for op in gauge_x_red {
        basis_ops.push(op);
    }
    for op in gauge_z_red {
        basis_ops.push(op);
    }

    let mut mat = vec![vec![0u8; basis_len]; cols];
    for (b, op) in basis_ops.iter().enumerate() {
        for q in 0..n_red {
            let p = op.get(q);
            if p == PAULI_X || p == PAULI_Y {
                mat[q][b] = 1;
            }
            if p == PAULI_Z || p == PAULI_Y {
                mat[n_red + q][b] = 1;
            }
        }
    }

    let mut out = Vec::with_capacity(touched_checks.len());
    for &a in touched_checks {
        let mut target = PauliOp::identity(n_red);
        for &(q, p) in &code.check_qubits[a] {
            if let Some(rq) = full_to_reduced[q] {
                target.set(rq, p);
            }
        }
        let mut rhs = vec![0u8; cols];
        for q in 0..n_red {
            let p = target.get(q);
            if p == PAULI_X || p == PAULI_Y {
                rhs[q] = 1;
            }
            if p == PAULI_Z || p == PAULI_Y {
                rhs[n_red + q] = 1;
            }
        }
        let sol = solve_gf2_system(&mat, &rhs)?;
        let mut sup_mask = 0u64;
        let mut gx_mask = 0u64;
        let mut gz_mask = 0u64;
        for (nu, &bit) in sol.iter().enumerate().take(r_c) {
            if bit != 0 {
                sup_mask |= 1u64 << nu;
            }
        }
        for mu in 0..r_g {
            if sol[r_c + mu] != 0 {
                gx_mask |= 1u64 << mu;
            }
            if sol[r_c + r_g + mu] != 0 {
                gz_mask |= 1u64 << mu;
            }
        }

        let mut prod = PauliOp::identity(n_red);
        for (nu, op) in sup_red.iter().enumerate().take(r_c) {
            if ((sup_mask >> nu) & 1) != 0 {
                prod.mul_assign(op);
            }
        }
        for mu in 0..r_g {
            let bx = ((gx_mask >> mu) & 1) != 0;
            let bz = ((gz_mask >> mu) & 1) != 0;
            if bx {
                prod.mul_assign(&gauge_x_red[mu]);
            }
            if bz {
                prod.mul_assign(&gauge_z_red[mu]);
            }
            if bx && bz {
                prod.phase = (prod.phase + 1) & 3;
            }
        }
        debug_assert_eq!(prod.x, target.x);
        debug_assert_eq!(prod.z, target.z);
        let xi_phase = (target.phase + 4 - prod.phase) & 3;
        out.push(TouchedCheckDecomp {
            check_idx: a,
            sup_mask,
            gx_mask,
            gz_mask,
            xi_phase,
        });
    }
    Ok(out)
}

fn clean_logicals_off_lambda(
    code: &StabilizerCode,
    lambda: &[usize],
    full_to_reduced: &[Option<usize>],
    n_red: usize,
) -> Result<(Vec<PauliOp>, Vec<PauliOp>)> {
    let r_g = lambda.len();
    let m = code.m;
    let eqs = 2 * r_g;
    let mut mat = vec![vec![0u8; m]; eqs];
    for (pos, &a) in code.indep_indices.iter().enumerate() {
        let g = &code.checks[a];
        for (li, &q) in lambda.iter().enumerate() {
            let p = g.get(q);
            if p == PAULI_X || p == PAULI_Y {
                mat[li][pos] = 1;
            }
            if p == PAULI_Z || p == PAULI_Y {
                mat[r_g + li][pos] = 1;
            }
        }
    }

    let clean_one = |op: &PauliOp| -> Result<PauliOp> {
        let mut rhs = vec![0u8; eqs];
        for (li, &q) in lambda.iter().enumerate() {
            let p = op.get(q);
            if p == PAULI_X || p == PAULI_Y {
                rhs[li] = 1;
            }
            if p == PAULI_Z || p == PAULI_Y {
                rhs[r_g + li] = 1;
            }
        }
        let sol = solve_gf2_system(&mat, &rhs)?;
        let mut cleaned = op.clone();
        for (pos, &bit) in sol.iter().enumerate() {
            if bit != 0 {
                cleaned = code.checks[code.indep_indices[pos]].mul(&cleaned);
            }
        }
        debug_assert!(lambda.iter().all(|&q| cleaned.get(q) == PAULI_I));
        let mut red = PauliOp::identity(n_red);
        red.phase = cleaned.phase;
        for (q, p) in cleaned.support() {
            if let Some(rq) = full_to_reduced[q] {
                red.set(rq, p);
            }
        }
        Ok(red)
    };

    let mut lx = Vec::with_capacity(code.k);
    let mut lz = Vec::with_capacity(code.k);
    for l in 0..code.k {
        lx.push(clean_one(&code.logical_x[l])?);
        lz.push(clean_one(&code.logical_z[l])?);
    }
    Ok((lx, lz))
}

fn build_bell_state(
    lambda: &[usize],
    gauge_x_full: &[PauliOp],
    gauge_z_full: &[PauliOp],
) -> Result<Vec<Complex64>> {
    let r_g = lambda.len();
    let total_q = 2 * r_g;
    let dim = 1usize << total_q;

    let mut gens = Vec::with_capacity(total_q);
    for mu in 0..r_g {
        let mut bx = PauliOp::identity(total_q);
        bx.phase = gauge_x_full[mu].phase;
        bx.set(mu, PAULI_X);
        for (li, &q) in lambda.iter().enumerate() {
            bx.set(r_g + li, gauge_x_full[mu].get(q));
        }
        gens.push(bx);

        let mut bz = PauliOp::identity(total_q);
        bz.phase = gauge_z_full[mu].phase;
        bz.set(mu, PAULI_Z);
        for (li, &q) in lambda.iter().enumerate() {
            bz.set(r_g + li, gauge_z_full[mu].get(q));
        }
        gens.push(bz);
    }

    for seed in 0..dim {
        let mut state = vec![ZERO; dim];
        state[seed] = ONE;
        for g in &gens {
            let applied = apply_pauli_op_to_sv(g, &state);
            for (s, a) in state.iter_mut().zip(&applied) {
                *s = (*s + *a) * 0.5;
            }
        }
        let n2: f64 = state.iter().map(|z| z.norm_sqr()).sum();
        if n2 > 1e-12 {
            let inv = 1.0 / n2.sqrt();
            let mut ph = ONE;
            for &z in &state {
                if z.norm() > 1e-12 {
                    ph = z.conj() / z.norm();
                    break;
                }
            }
            for z in &mut state {
                *z *= inv * ph;
            }
            return Ok(state);
        }
    }
    Err(PrismError::InvalidParameter {
        message: "failed to construct Bell state for leakage sector".into(),
    })
}

fn solve_gf2_system(mat: &[Vec<u8>], rhs: &[u8]) -> Result<Vec<u8>> {
    let rows = mat.len();
    let cols = if rows == 0 { 0 } else { mat[0].len() };
    let mut aug = vec![vec![0u8; cols + 1]; rows];
    for r in 0..rows {
        aug[r][..cols].copy_from_slice(&mat[r]);
        aug[r][cols] = rhs[r] & 1;
    }
    let mut piv_cols = Vec::new();
    let mut r = 0;
    for col in 0..cols {
        if r >= rows {
            break;
        }
        let Some(pr) = (r..rows).find(|&i| aug[i][col] == 1) else {
            continue;
        };
        aug.swap(r, pr);
        for i in 0..rows {
            if i != r && aug[i][col] == 1 {
                let piv_row = aug[r].clone();
                for (dst, &src) in aug[i][col..=cols].iter_mut().zip(&piv_row[col..=cols]) {
                    *dst ^= src;
                }
            }
        }
        piv_cols.push((r, col));
        r += 1;
    }
    for row in aug.iter().skip(r) {
        if row[cols] != 0 {
            return Err(PrismError::InvalidParameter {
                message: "GF(2) linear system has no solution".into(),
            });
        }
    }
    let mut sol = vec![0u8; cols];
    for (row_idx, col) in piv_cols {
        sol[col] = aug[row_idx][cols];
    }
    Ok(sol)
}

#[inline]
pub(crate) fn pauli_2x2(p: u8) -> [[Complex64; 2]; 2] {
    match p {
        PAULI_I => [[ONE, ZERO], [ZERO, ONE]],
        PAULI_X => [[ZERO, ONE], [ONE, ZERO]],
        PAULI_Y => [
            [ZERO, Complex64::new(0.0, -1.0)],
            [Complex64::new(0.0, 1.0), ZERO],
        ],
        PAULI_Z => [[ONE, ZERO], [ZERO, -ONE]],
        _ => [[ONE, ZERO], [ZERO, ONE]],
    }
}
