//! Single-round coherent physical noise channels, crosstalk bonds, and Ursell configuration.

use num_complex::Complex64;
use smallvec::SmallVec;

use super::core_elim::ScaledComplex;
use super::pauli::{PAULI_I, PAULI_Z, pauli_anticommutes};

const ZERO: Complex64 = Complex64::new(0.0, 0.0);

/// Ordered two-qubit coherent crosstalk gate `exp(-i phi/2 P_u P_v)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrosstalkBond {
    pub u: usize,
    pub v: usize,
    pub pauli_u: u8,
    pub pauli_v: u8,
    pub phi: f64,
    pub(crate) cos_half: f64,
    pub(crate) kappa: Complex64,
}

impl CrosstalkBond {
    /// Construct `exp(-i phi/2 P_u P_v)` with `pauli_u, pauli_v in {1=X, 2=Y, 3=Z}`.
    pub fn new(u: usize, v: usize, pauli_u: u8, pauli_v: u8, phi: f64) -> Self {
        let half = 0.5 * phi;
        let cos_half = half.cos();
        let sin_half = half.sin();
        let kappa = if cos_half.abs() > 1e-14 {
            Complex64::new(0.0, -sin_half / cos_half)
        } else {
            Complex64::new(0.0, -sin_half.signum() * 1e14)
        };
        Self {
            u,
            v,
            pauli_u,
            pauli_v,
            phi,
            cos_half,
            kappa,
        }
    }

    /// Construct a `ZZ` crosstalk bond `exp(-i phi/2 Z_u Z_v)`.
    pub fn zz(u: usize, v: usize, phi: f64) -> Self {
        Self::new(u, v, PAULI_Z, PAULI_Z, phi)
    }

    /// Conjugate this crosstalk bond by single-qubit Paulis `c_u` and `c_v`.
    pub fn conjugated(&self, c_u: u8, c_v: u8) -> Self {
        let anticomm =
            pauli_anticommutes(c_u, self.pauli_u) ^ pauli_anticommutes(c_v, self.pauli_v);
        if anticomm != 0 {
            Self::new(self.u, self.v, self.pauli_u, self.pauli_v, -self.phi)
        } else {
            *self
        }
    }
}

/// Single-round coherent physical noise: per-qubit `2x2` operators plus ordered
/// two-qubit crosstalk bonds applied after the single-qubit layer.
#[derive(Debug, Clone)]
pub struct CoherentRoundNoise {
    /// Per-qubit Pauli expansion `[c_I, c_X, c_Y, c_Z]` where `u_j = sum_P c_P P`.
    pub u_pauli: Vec<[Complex64; 4]>,
    pub(crate) u_max_abs: Vec<f64>,
    /// Ordered two-qubit crosstalk gates applied after the single-qubit layer.
    pub bonds: Vec<CrosstalkBond>,
    pub(crate) qubit_bonds_desc: Vec<SmallVec<[(usize, u8); 8]>>,
    pub(crate) bond_cos_prefactor: ScaledComplex,
}

impl CoherentRoundNoise {
    /// Build from explicit per-qubit `2x2` matrices and ordered crosstalk bonds.
    pub fn from_matrices(matrices: &[[[Complex64; 2]; 2]], bonds: Vec<CrosstalkBond>) -> Self {
        let n = matrices.len();
        let mut u_pauli = Vec::with_capacity(n);
        let mut u_max_abs = Vec::with_capacity(n);
        for m in matrices {
            let p = pauli_decomp_2x2(m);
            let mx = p.iter().map(|c| c.norm()).fold(0.0f64, f64::max);
            u_pauli.push(p);
            u_max_abs.push(mx);
        }

        let mut qubit_bonds_desc: Vec<SmallVec<[(usize, u8); 8]>> = vec![SmallVec::new(); n];
        let mut bond_cos_prefactor = ScaledComplex::ONE;
        for (e_idx, b) in bonds.iter().enumerate().rev() {
            qubit_bonds_desc[b.u].push((e_idx, b.pauli_u));
            qubit_bonds_desc[b.v].push((e_idx, b.pauli_v));
            bond_cos_prefactor = bond_cos_prefactor.mul_complex(Complex64::new(b.cos_half, 0.0));
        }

        Self {
            u_pauli,
            u_max_abs,
            bonds,
            qubit_bonds_desc,
            bond_cos_prefactor,
        }
    }

    /// Build uniform 3-axis coherent rotation `Rz(rz) * Ry(ry) * Rx(rx)` on `n` qubits
    /// plus uniform `ZZ` crosstalk of angle `phi_zz` on `zz_edges`.
    pub fn uniform_3axis_zz(
        n: usize,
        rx: f64,
        ry: f64,
        rz: f64,
        zz_edges: &[(usize, usize)],
        phi_zz: f64,
    ) -> Self {
        let u = unitary_rz_ry_rx(rx, ry, rz);
        let matrices = vec![u; n];
        let bonds = if phi_zz.abs() > 0.0 {
            zz_edges
                .iter()
                .map(|&(u, v)| CrosstalkBond::zz(u, v, phi_zz))
                .collect()
        } else {
            Vec::new()
        };
        Self::from_matrices(&matrices, bonds)
    }

    /// Conjugate every single-qubit operator and crosstalk bond by a physical Pauli frame.
    pub fn conjugated_by_pauli(&self, c_paulis: &[u8]) -> Self {
        let n = self.u_pauli.len();
        debug_assert_eq!(c_paulis.len(), n);
        let mut u_pauli = self.u_pauli.clone();
        for (q, uq) in u_pauli.iter_mut().enumerate().take(n) {
            let cp = c_paulis[q];
            if cp == PAULI_I {
                continue;
            }
            for (p, slot) in uq.iter_mut().enumerate().take(4).skip(1) {
                if pauli_anticommutes(cp, p as u8) != 0 {
                    *slot = -*slot;
                }
            }
        }
        let bonds: Vec<CrosstalkBond> = self
            .bonds
            .iter()
            .map(|b| b.conjugated(c_paulis[b.u], c_paulis[b.v]))
            .collect();
        let mut qubit_bonds_desc: Vec<SmallVec<[(usize, u8); 8]>> = vec![SmallVec::new(); n];
        let mut bond_cos_prefactor = ScaledComplex::ONE;
        for (e_idx, b) in bonds.iter().enumerate().rev() {
            qubit_bonds_desc[b.u].push((e_idx, b.pauli_u));
            qubit_bonds_desc[b.v].push((e_idx, b.pauli_v));
            bond_cos_prefactor = bond_cos_prefactor.mul_complex(Complex64::new(b.cos_half, 0.0));
        }
        Self {
            u_pauli,
            u_max_abs: self.u_max_abs.clone(),
            bonds,
            qubit_bonds_desc,
            bond_cos_prefactor,
        }
    }

    /// Reconstruct the `2x2` matrix for qubit `q` from its Pauli coefficients.
    #[inline]
    pub fn matrix_2x2(&self, q: usize) -> [[Complex64; 2]; 2] {
        let [ci, cx, cy, cz] = self.u_pauli[q];
        let iy = Complex64::new(-cy.im, cy.re);
        [[ci + cz, cx - iy], [cx + iy, ci - cz]]
    }
}

/// Exact `2x2` matrix for `Rz(rz) * Ry(ry) * Rx(rx)`.
pub(crate) fn unitary_rz_ry_rx(rx: f64, ry: f64, rz: f64) -> [[Complex64; 2]; 2] {
    let cx = (0.5 * rx).cos();
    let sx = (0.5 * rx).sin();
    let cy = (0.5 * ry).cos();
    let sy = (0.5 * ry).sin();
    let cz = (0.5 * rz).cos();
    let sz = (0.5 * rz).sin();

    let rx_m = [
        [Complex64::new(cx, 0.0), Complex64::new(0.0, -sx)],
        [Complex64::new(0.0, -sx), Complex64::new(cx, 0.0)],
    ];
    let ry_m = [
        [Complex64::new(cy, 0.0), Complex64::new(-sy, 0.0)],
        [Complex64::new(sy, 0.0), Complex64::new(cy, 0.0)],
    ];
    let rz_m = [
        [Complex64::new(cz, -sz), ZERO],
        [ZERO, Complex64::new(cz, sz)],
    ];
    mat2_mul(&rz_m, &mat2_mul(&ry_m, &rx_m))
}

#[inline]
pub(crate) fn mat2_mul(a: &[[Complex64; 2]; 2], b: &[[Complex64; 2]; 2]) -> [[Complex64; 2]; 2] {
    [
        [
            a[0][0] * b[0][0] + a[0][1] * b[1][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1],
        ],
        [
            a[1][0] * b[0][0] + a[1][1] * b[1][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1],
        ],
    ]
}

/// Pauli expansion `[c_I, c_X, c_Y, c_Z]` of a `2x2` matrix `M = sum_P c_P P`.
#[inline]
pub(crate) fn pauli_decomp_2x2(m: &[[Complex64; 2]; 2]) -> [Complex64; 4] {
    let half = 0.5;
    let c_i = (m[0][0] + m[1][1]) * half;
    let c_x = (m[0][1] + m[1][0]) * half;
    let c_y = Complex64::new(0.0, half) * (m[0][1] - m[1][0]);
    let c_z = (m[0][0] - m[1][1]) * half;
    [c_i, c_x, c_y, c_z]
}

/// Configuration for defect-core decimation and degree-filtered Ursell + Dlog-Pade.
#[derive(Debug, Clone, Copy)]
pub struct UrsellConfig {
    /// Maximum homotopy degree `R` (default `12`).
    pub r_max: usize,
    /// Flip-ratio threshold pulling checks or bonds into `V_core` (default `0.25`).
    pub rho_thresh: f64,
    /// Maximum treewidth cap for exact core contraction (default `12`).
    pub tw_max: usize,
    /// Maximum checks per bulk polymer cluster (default `3`).
    pub k_max_chk: usize,
    /// Maximum crosstalk bonds per bulk polymer cluster (default `4`).
    pub k_max_bond: usize,
    /// Force exact min-fill core elimination over all checks and bonds.
    pub force_exact_core: bool,
    /// Force full SVD Dlog-Pade even when `kappa_kp < 0.05`.
    pub force_pade: bool,
}

impl Default for UrsellConfig {
    fn default() -> Self {
        Self {
            r_max: 12,
            rho_thresh: 0.25,
            tw_max: 12,
            k_max_chk: 3,
            k_max_bond: 4,
            force_exact_core: false,
            force_pade: false,
        }
    }
}
