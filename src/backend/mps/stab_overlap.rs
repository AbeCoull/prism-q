//! Native contraction for `|<phi_MPS | psi_stab>|^2` beyond the dense export cap.
//!
//! Uses a two-tier strategy:
//! 1. Small X-rank coset (`k <= MAX_COSET_RANK`): exact Gray-code evaluation of
//!    the `2^k` support basis states against the MPS in `O(2^k * n * chi^2)` with
//!    zero bond growth.
//! 2. General stabilizer state: reduces the `n` generators into clipped gauge
//!    (minimal spans `[l, r]`) and applies each projector `(I + g_j) / 2` as a
//!    bond-2 MPO on `[l, r]` with SVD compression, returning `(overlap_sq, exact)`.

use num_complex::Complex64;

use super::{MpsBackend, ONE, ZERO};
use crate::backend::stabilizer::dense::coset_decomposition_words;
use crate::backend::stabilizer::kernels::rowmul_words;
use crate::backend::tensor_linalg::{ChainSite, svd_with_workspace_seq, truncated_svd_rank};
use crate::error::Result;

/// Maximum X-rank `k` for exact coset summation (`2^12 = 4096` basis terms).
const MAX_COSET_RANK: usize = 12;

/// Norm-squared floor below which the projected MPS is orthogonal (`overlap = 0`).
const ORTHOGONAL_NORM_SQ_FLOOR: f64 = 1e-30;

const POWERS_OF_I: [Complex64; 4] = [
    Complex64::new(1.0, 0.0),
    Complex64::new(0.0, 1.0),
    Complex64::new(-1.0, 0.0),
    Complex64::new(0.0, -1.0),
];

/// Evaluate `<phi_MPS | x>` for an arbitrary `n`-bit computational basis state
/// `bits` (packed into `u64` words, logical qubit `q` at bit `q % 64`).
fn mps_basis_amplitude(
    mps: &MpsBackend,
    bits: &[u64],
    cur: &mut Vec<Complex64>,
    next: &mut Vec<Complex64>,
) -> Complex64 {
    cur.clear();
    cur.push(ONE);
    for site in 0..mps.num_qubits {
        let logical = mps.logical_for_site(site);
        let bit = ((bits[logical >> 6] >> (logical & 63)) & 1) as usize;
        let t = &mps.sites[site];
        let bl = t.bond_left;
        let br = t.bond_right;
        next.clear();
        next.resize(br, ZERO);
        for (alpha, &l) in cur[..bl].iter().enumerate() {
            if l == ZERO {
                continue;
            }
            let row = &t.data[alpha * (2 * br) + bit * br..alpha * (2 * br) + (bit + 1) * br];
            for (dst, &src) in next.iter_mut().zip(row) {
                *dst += l * src;
            }
        }
        std::mem::swap(cur, next);
    }
    cur.first().copied().unwrap_or(ZERO)
}

/// Compute `|<phi_MPS | psi_stab>|^2` via exact Gray-code coset summation for
/// `k <= MAX_COSET_RANK` non-diagonal generators.
fn overlap_via_coset(
    mps: &MpsBackend,
    mps_norm_sq: f64,
    seed: &[u64],
    gen_x: &[Vec<u64>],
    gen_z: &[Vec<u64>],
    gen_phase: &[bool],
) -> f64 {
    let k = gen_x.len();
    let nw = seed.len();
    let mut y = seed.to_vec();
    let mut alpha = ONE;
    let mut cur = Vec::with_capacity(64);
    let mut next = Vec::with_capacity(64);

    let mut sum = alpha * mps_basis_amplitude(mps, &y, &mut cur, &mut next).conj();

    let total = 1usize << k;
    for step in 1..total {
        // Gray code bit flipped at `step` is `step.trailing_zeros()`.
        let j = step.trailing_zeros() as usize;
        let gx = &gen_x[j];
        let gz = &gen_z[j];
        let mut dot_zy = 0u32;
        let mut pop_xz = 0u32;
        for w in 0..nw {
            dot_zy ^= (gz[w] & y[w]).count_ones();
            pop_xz += (gx[w] & gz[w]).count_ones();
            y[w] ^= gx[w];
        }
        let flip_sign = gen_phase[j] ^ ((dot_zy & 1) == 1);
        let mut factor = POWERS_OF_I[(pop_xz & 3) as usize];
        if flip_sign {
            factor = -factor;
        }
        alpha *= factor;
        sum += alpha * mps_basis_amplitude(mps, &y, &mut cur, &mut next).conj();
    }

    let inv_coset = 2.0_f64.powi(-(k as i32));
    crate::backend::overlap::normalized(sum.norm_sqr() * inv_coset, mps_norm_sq, 1.0)
}

/// Site-ordered Pauli generator over `n` MPS physical sites: `0=I, 1=X, 2=Z, 3=Y`.
struct SiteGenerator {
    paulis: Vec<u8>,
    neg: bool,
    left: usize,
    right: usize,
}

/// Convert the `n` stabilizer rows into physical-site order and reduce them to
/// clipped gauge (left-echelon then right-echelon) to minimize generator spans.
fn clipped_gauge_generators(
    xz: &[u64],
    phase: &[bool],
    n: usize,
    nw: usize,
    logical_to_site: &[usize],
) -> Vec<SiteGenerator> {
    let stride = 2 * nw;
    // Remap logical qubits into MPS physical site order so rowmul stays exact
    // while elimination minimizes physical site span [l, r].
    let mut rows = vec![0u64; n * stride];
    let mut signs = vec![false; n];
    for r in 0..n {
        let src_base = (r + n) * stride;
        let dst_base = r * stride;
        signs[r] = phase[r + n];
        for (logical, &site) in logical_to_site.iter().enumerate().take(n) {
            let sw = logical >> 6;
            let sm = 1u64 << (logical & 63);
            let dw = site >> 6;
            let dm = 1u64 << (site & 63);
            if (xz[src_base + sw] & sm) != 0 {
                rows[dst_base + dw] |= dm;
            }
            if (xz[src_base + nw + sw] & sm) != 0 {
                rows[dst_base + nw + dw] |= dm;
            }
        }
    }

    let row_mul = |rows: &mut [u64], signs: &mut [bool], src: usize, dst: usize| {
        if src == dst {
            return;
        }
        let initial = 2 * u64::from(signs[src]) + 2 * u64::from(signs[dst]);
        let (a_base, b_base) = (src * stride, dst * stride);
        let sum = if src < dst {
            let (head, tail) = rows.split_at_mut(b_base);
            let (sx, sz) = head[a_base..a_base + stride].split_at(nw);
            let (dx, dz) = tail[..stride].split_at_mut(nw);
            rowmul_words(dx, dz, sx, sz, initial)
        } else {
            let (head, tail) = rows.split_at_mut(a_base);
            let (dx, dz) = head[b_base..b_base + stride].split_at_mut(nw);
            let (sx, sz) = tail[..stride].split_at(nw);
            rowmul_words(dx, dz, sx, sz, initial)
        };
        signs[dst] = (sum & 3) == 2;
    };

    let has_site_bit = |rows: &[u64], r: usize, site: usize, z_half: bool| -> bool {
        let w = (if z_half { nw } else { 0 }) + (site >> 6);
        let m = 1u64 << (site & 63);
        (rows[r * stride + w] & m) != 0
    };

    // Pass 1: forward elimination from left to right (maximizes left endpoints).
    let mut rank = 0usize;
    for site in 0..n {
        for z_half in [false, true] {
            let Some(piv) = (rank..n).find(|&r| has_site_bit(&rows, r, site, z_half)) else {
                continue;
            };
            if piv != rank {
                for w in 0..stride {
                    rows.swap(rank * stride + w, piv * stride + w);
                }
                signs.swap(rank, piv);
            }
            for r in (rank + 1)..n {
                if has_site_bit(&rows, r, site, z_half) {
                    row_mul(&mut rows, &mut signs, rank, r);
                }
            }
            rank += 1;
            if rank == n {
                break;
            }
        }
        if rank == n {
            break;
        }
    }

    // Pass 2: backward reduction from right to left preserving left endpoints
    // (clipped gauge: only eliminate earlier rows with pivot strictly below).
    let left_of = |rows: &[u64], r: usize| -> usize {
        for site in 0..n {
            if has_site_bit(rows, r, site, false) || has_site_bit(rows, r, site, true) {
                return site;
            }
        }
        n
    };
    let mut used_piv = vec![false; n];
    for site in (0..n).rev() {
        for z_half in [true, false] {
            // Pick the row with largest left endpoint that has this right bit set.
            let piv = (0..n)
                .filter(|&r| !used_piv[r] && has_site_bit(&rows, r, site, z_half))
                .max_by_key(|&r| left_of(&rows, r));
            let Some(p) = piv else { continue };
            used_piv[p] = true;
            let p_left = left_of(&rows, p);
            for r in 0..n {
                if r != p && left_of(&rows, r) <= p_left && has_site_bit(&rows, r, site, z_half) {
                    row_mul(&mut rows, &mut signs, p, r);
                }
            }
        }
    }

    let mut gens = Vec::with_capacity(n);
    for (r, &neg) in signs.iter().enumerate().take(n) {
        let mut paulis = vec![0u8; n];
        let mut left = n;
        let mut right = 0usize;
        for (site, slot) in paulis.iter_mut().enumerate().take(n) {
            let x = has_site_bit(&rows, r, site, false);
            let z = has_site_bit(&rows, r, site, true);
            let code = u8::from(x) | (u8::from(z) << 1);
            *slot = code;
            if code != 0 {
                left = left.min(site);
                right = right.max(site);
            }
        }
        if left < n {
            gens.push(SiteGenerator {
                paulis,
                neg,
                left,
                right,
            });
        }
    }

    // Sort by span width ascending so 1-local projectors collapse qubits first
    // with zero bond growth.
    gens.sort_by_key(|g| (g.right - g.left, g.left));
    gens
}

/// Apply Pauli `code` (`0=I, 1=X, 2=Z, 3=Y`) to a single `(i=0, i=1)` slice pair.
#[inline(always)]
fn pauli_pair(code: u8, v0: Complex64, v1: Complex64) -> (Complex64, Complex64) {
    match code {
        0 => (v0, v1),
        1 => (v1, v0),
        2 => (v0, -v1),
        3 => (Complex64::new(v1.im, -v1.re), Complex64::new(-v0.im, v0.re)),
        _ => unreachable!(),
    }
}

/// Apply projector `(I + s * g) / 2` onto `mps` over span `[g.left, g.right]`,
/// compressing bonds inside the span via SVD, and return `(norm_sq_factor, exact)`.
fn apply_stabilizer_projector(
    mps: &mut MpsBackend,
    g: &SiteGenerator,
    max_bond_dim: usize,
) -> (f64, bool) {
    let s = if g.neg { -1.0 } else { 1.0 };

    if g.left == g.right {
        // 1-local projector: bond-1 2x2 matrix 0.5 * (I + s * P) applied in place!
        let site = g.left;
        let code = g.paulis[site];
        let t = &mut mps.sites[site];
        let bl = t.bond_left;
        let br = t.bond_right;
        for alpha in 0..bl {
            let base = alpha * (2 * br);
            for beta in 0..br {
                let v0 = t.data[base + beta];
                let v1 = t.data[base + br + beta];
                let (p0, p1) = pauli_pair(code, v0, v1);
                t.data[base + beta] = 0.5 * (v0 + s * p0);
                t.data[base + br + beta] = 0.5 * (v1 + s * p1);
            }
        }
        mps.center = None;
        let norm_sq = normalize_mps_at(mps, site);
        return (norm_sq, true);
    }

    let l = g.left;
    let r = g.right;

    // 1. Left boundary site `l`: bond_right doubles (channel 0 = 0.5*I, channel 1 = 0.5*s*P_l).
    {
        let t = &mps.sites[l];
        let bl = t.bond_left;
        let br = t.bond_right;
        let code = g.paulis[l];
        let new_br = 2 * br;
        let mut data = vec![ZERO; bl * 2 * new_br];
        for alpha in 0..bl {
            let src = alpha * (2 * br);
            let dst = alpha * (2 * new_br);
            for beta in 0..br {
                let v0 = t.data[src + beta];
                let v1 = t.data[src + br + beta];
                let (p0, p1) = pauli_pair(code, v0, v1);
                data[dst + beta] = 0.5 * v0;
                data[dst + br + beta] = 0.5 * s * p0;
                data[dst + new_br + beta] = 0.5 * v1;
                data[dst + new_br + br + beta] = 0.5 * s * p1;
            }
        }
        mps.sites[l] = ChainSite {
            bond_left: bl,
            bond_right: new_br,
            data,
        };
    }

    // 2. Interior sites `l + 1 .. r`: diagonal bond-2 MPO (channel 0 = I, channel 1 = P_q).
    for site in (l + 1)..r {
        let t = &mps.sites[site];
        let bl = t.bond_left;
        let br = t.bond_right;
        let code = g.paulis[site];
        let new_bl = 2 * bl;
        let new_br = 2 * br;
        let mut data = vec![ZERO; new_bl * 2 * new_br];
        for alpha in 0..bl {
            let src = alpha * (2 * br);
            let dst0 = alpha * (2 * new_br);
            let dst1 = (bl + alpha) * (2 * new_br);
            for beta in 0..br {
                let v0 = t.data[src + beta];
                let v1 = t.data[src + br + beta];
                let (p0, p1) = pauli_pair(code, v0, v1);
                // Channel 0 -> 0
                data[dst0 + beta] = v0;
                data[dst0 + new_br + beta] = v1;
                // Channel 1 -> 1
                data[dst1 + br + beta] = p0;
                data[dst1 + new_br + br + beta] = p1;
            }
        }
        mps.sites[site] = ChainSite {
            bond_left: new_bl,
            bond_right: new_br,
            data,
        };
    }

    // 3. Right boundary site `r`: bond_left doubles (channel 0 = I, channel 1 = P_r).
    {
        let t = &mps.sites[r];
        let bl = t.bond_left;
        let br = t.bond_right;
        let code = g.paulis[r];
        let new_bl = 2 * bl;
        let mut data = vec![ZERO; new_bl * 2 * br];
        for alpha in 0..bl {
            let src = alpha * (2 * br);
            let dst0 = alpha * (2 * br);
            let dst1 = (bl + alpha) * (2 * br);
            for beta in 0..br {
                let v0 = t.data[src + beta];
                let v1 = t.data[src + br + beta];
                let (p0, p1) = pauli_pair(code, v0, v1);
                data[dst0 + beta] = v0;
                data[dst0 + br + beta] = v1;
                data[dst1 + beta] = p0;
                data[dst1 + br + beta] = p1;
            }
        }
        mps.sites[r] = ChainSite {
            bond_left: new_bl,
            bond_right: br,
            data,
        };
    }

    // 4. Right-canonicalize from `n - 1` down to `l`, then SVD-compress left-to-right
    //    across `l..r`, tracking whether any singular value beyond tolerance was dropped.
    mps.center = None;
    mps.establish_center(l);
    let mut exact = true;
    for site in l..r {
        if !svd_compress_bond(mps, site, max_bond_dim) {
            exact = false;
        }
    }
    let norm_sq = normalize_mps_at(mps, r);
    (norm_sq, exact)
}

/// SVD-compress the bond between `site` and `site + 1`, shifting orthogonality
/// center from `site` to `site + 1`. Returns `true` if no significant weight
/// was discarded.
fn svd_compress_bond(mps: &mut MpsBackend, site: usize, max_bond_dim: usize) -> bool {
    let t = &mps.sites[site];
    let rows = t.bond_left * 2;
    let cols = t.bond_right;
    // Build column-major `rows x cols` matrix for SVD.
    let mut mat = vec![ZERO; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            mat[c * rows + r] = t.data[r * cols + c];
        }
    }
    svd_with_workspace_seq(&mut mps.svd, &mat, rows, cols);
    let svd = &mps.svd.result;
    let rank = truncated_svd_rank(&svd.s, mps.svd_epsilon, max_bond_dim).max(1);
    let discarded_sq: f64 = svd.s[rank..].iter().map(|&v| v * v).sum();
    let total_sq: f64 = svd.s.iter().map(|&v| v * v).sum();
    let exact = discarded_sq <= 1e-22 * total_sq.max(1.0);

    // U is column-major `U[k * rows + r]`; write row-major `rows x rank`.
    let mut u_data = vec![ZERO; rows * rank];
    for r in 0..rows {
        for k in 0..rank {
            u_data[r * rank + k] = svd.u[k * rows + r];
        }
    }
    mps.sites[site] = ChainSite {
        bond_left: t.bond_left,
        bond_right: rank,
        data: u_data,
    };

    // Absorb `diag(s[0..rank]) * Vt[0..rank, 0..cols]` into `site + 1`.
    // Vt is row-major `Vt[k * cols + c]`.
    let next = &mps.sites[site + 1];
    let next_cols = 2 * next.bond_right;
    let mut sv = vec![ZERO; rank * cols];
    for k in 0..rank {
        let sk = svd.s[k];
        for c in 0..cols {
            sv[k * cols + c] = sk * svd.vt[k * cols + c];
        }
    }
    let mut next_data = vec![ZERO; rank * next_cols];
    for k in 0..rank {
        for c in 0..cols {
            let factor = sv[k * cols + c];
            if factor == ZERO {
                continue;
            }
            let src = &next.data[c * next_cols..(c + 1) * next_cols];
            let dst = &mut next_data[k * next_cols..(k + 1) * next_cols];
            for (d, &v) in dst.iter_mut().zip(src) {
                *d += factor * v;
            }
        }
    }
    mps.sites[site + 1] = ChainSite {
        bond_left: rank,
        bond_right: next.bond_right,
        data: next_data,
    };
    mps.center = Some(site + 1);
    exact
}

/// Normalize the MPS at its orthogonality center `site`, returning `||psi||^2`.
fn normalize_mps_at(mps: &mut MpsBackend, site: usize) -> f64 {
    if mps.center != Some(site) {
        if mps.center.is_some() {
            mps.move_center(site);
        } else {
            mps.establish_center(site);
        }
    }
    let norm_sq: f64 = mps.sites[site].data.iter().map(|v| v.norm_sqr()).sum();
    if norm_sq <= ORTHOGONAL_NORM_SQ_FLOOR {
        return 0.0;
    }
    let inv = 1.0 / norm_sq.sqrt();
    for v in &mut mps.sites[site].data {
        *v *= inv;
    }
    norm_sq
}

/// Compute `|<phi_MPS | psi_stab>|^2` natively without exporting a dense `2^n`
/// statevector, returning `(overlap_sq, exact)`.
pub(crate) fn mps_stabilizer_overlap_sq(
    mps: &MpsBackend,
    xz: &[u64],
    phase: &[bool],
    n: usize,
    max_bond_dim: usize,
) -> Result<(f64, bool)> {
    crate::backend::overlap::require_equal_width(mps.num_qubits, n)?;
    if n == 0 {
        return Ok((1.0, true));
    }

    let nw = n.div_ceil(64);
    let stride = 2 * nw;
    let mps_norm_sq = mps.inner_product(mps)?.re;
    if mps_norm_sq <= ORTHOGONAL_NORM_SQ_FLOOR {
        return Ok((0.0, true));
    }

    // Tier 1: small X-rank coset (exact, O(2^k * n * chi^2), zero bond growth).
    let (seed, gen_x, gen_z, gen_phase) = coset_decomposition_words(xz, phase, n, nw, stride);
    if gen_x.len() <= MAX_COSET_RANK {
        let ov = overlap_via_coset(mps, mps_norm_sq, &seed, &gen_x, &gen_z, &gen_phase);
        return Ok((ov, true));
    }

    // Tier 2: clipped-gauge sequential stabilizer projector MPO contraction.
    let gens = clipped_gauge_generators(xz, phase, n, nw, &mps.logical_to_site);
    let mut work = mps.clone();
    work.max_bond_dim = max_bond_dim;
    let initial_norm = normalize_mps_at(&mut work, 0);
    if initial_norm <= ORTHOGONAL_NORM_SQ_FLOOR {
        return Ok((0.0, true));
    }

    let mut log_norm_sq = 0.0f64;
    let mut all_exact = true;
    for g in &gens {
        let (factor, exact) = apply_stabilizer_projector(&mut work, g, max_bond_dim);
        all_exact &= exact;
        if factor <= ORTHOGONAL_NORM_SQ_FLOOR {
            return Ok((0.0, all_exact));
        }
        log_norm_sq += factor.ln();
    }

    let overlap_sq = log_norm_sq.exp().clamp(0.0, 1.0);
    Ok((overlap_sq, all_exact))
}
