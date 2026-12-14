//! Single-qubit, two-qubit, bubble-routed, and center-ordered gate application on the MPS chain.

use num_complex::Complex64;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[cfg(feature = "parallel")]
use super::MIN_BOND_FOR_PAR;
use super::linalg::{cu_phase_swap_matrix, swap_gate_qubits};
use super::svd::{
    WeightSide, cut_rank, discards_resolvable_weight, fill_isometry_site_data,
    fill_scaled_u_site_data, fill_scaled_vt_data, fill_vt_site_data, scratch_slice,
    svd_with_workspace, truncated_svd_rank,
};
#[cfg(feature = "parallel")]
use super::svd::{try_full_rank_no_svd, try_gram_evd_factor, write_gram_evd_sites};
use super::{MpsBackend, ONE, SiteTensor, ZERO};
use crate::backend::gemm::gemm_nn;
use crate::backend::{Backend, simd};
use crate::circuit::Instruction;
use crate::error::Result;
use crate::gates::{Gate, mcu_matrix};

impl MpsBackend {
    /// Apply a single-qubit unitary to `site` in place.
    ///
    /// A unitary leaves the gauge alone: `sum_i conj(u[i][j]) u[i][k]` is
    /// `delta_jk`, which collapses the site's isometry sum back to the one it
    /// had, so a recorded center survives untouched. An arbitrary matrix does
    /// not, which is why [`Backend::apply_1q_matrix`] drops the center first.
    #[inline(always)]
    pub(super) fn apply_single_qubit_gate(&mut self, site: usize, u: &[[Complex64; 2]; 2]) {
        self.fresh_zero = false;
        let t = &mut self.sites[site];
        let bl = t.bond_left;
        let br = t.bond_right;
        let prepared = simd::PreparedGate1q::new(u);
        for alpha in 0..bl {
            let base = alpha * (2 * br);
            let (lo, hi) = t.data[base..base + 2 * br].split_at_mut(br);
            prepared.apply_slice_pairs(lo, hi);
        }
    }

    /// Apply a two-qubit gate to the pair at `left_site` and `left_site + 1`.
    ///
    /// The cut this makes is exact in the 2-norm only against an orthonormal
    /// environment, so the pair takes the orthogonality center first wherever
    /// the cut can lose anything: before the factorization when
    /// [`Self::cut_can_lose`] says so from the rank and the chain's bonds, and
    /// after it when the spectrum shows a threshold cut dropping a resolvable
    /// value, in which case the pair is cut again in gauge. A pair under both
    /// marks stays off the walk entirely. Maintaining a center already
    /// recorded costs one to three steps, well under rebuilding it, so a chain
    /// that has one keeps it on every pair.
    pub(super) fn apply_adjacent_two_qubit(
        &mut self,
        gate: &[[Complex64; 4]; 4],
        left_site: usize,
        left_is_first_qubit: bool,
    ) -> Result<()> {
        if !self.cut_adjacent_pair(gate, left_site, left_is_first_qubit)? {
            self.establish_center(left_site);
            self.cut_adjacent_pair(gate, left_site, left_is_first_qubit)?;
        }
        Ok(())
    }

    /// One attempt at [`Self::apply_adjacent_two_qubit`]. Returns `false`,
    /// having written nothing, when the chain has no center and the cut would
    /// drop a value the factorization resolves.
    pub(super) fn cut_adjacent_pair(
        &mut self,
        gate: &[[Complex64; 4]; 4],
        left_site: usize,
        left_is_first_qubit: bool,
    ) -> Result<bool> {
        self.fresh_zero = false;
        let right_site = left_site + 1;
        let bl = self.sites[left_site].bond_left;
        let bond_mid = self.sites[left_site].bond_right;
        let br = self.sites[right_site].bond_right;

        // Live contraction buffers: theta, theta_prime, and the SVD input plus
        // its internals at 4*bl*br each (about five at peak), and the right
        // transpose at 2*bond_mid*br.
        let workspace = 20u128 * bl as u128 * br as u128 + 2u128 * bond_mid as u128 * br as u128;
        if workspace > self.workspace_cap {
            return Err(crate::backend::workspace_allocation_error(
                "mps",
                "two-qubit gate application",
                workspace,
                &self.limits,
            ));
        }

        let maintained = self.center.is_some() || self.cut_can_lose(cut_rank(bl, bond_mid, br));
        let weight = if maintained {
            self.prepare_center(left_site)
        } else {
            WeightSide::Right
        };

        // A move rewrites the bonds it crosses at the rank it finds, so the
        // shapes are read again here.
        let bl = self.sites[left_site].bond_left;
        let bond_mid = self.sites[left_site].bond_right;
        let br = self.sites[right_site].bond_right;

        let g = if left_is_first_qubit {
            *gate
        } else {
            swap_gate_qubits(gate)
        };

        // 1. Contract: Θ[α, i, j, β] = Σ_γ A[k][α,i,γ] · A[k+1][γ,j,β]
        let left_data = &self.sites[left_site].data;
        let right_data = &self.sites[right_site].data;
        let chunk_size = 4 * br;
        let theta = scratch_slice(&mut self.scratch_theta, bl * chunk_size);
        gemm_nn(theta, left_data, right_data, bl * 2, bond_mid, 2 * br);

        self.split_contracted_two_site(Some(&g), left_site, weight, maintained)
    }

    /// Apply an optional already-oriented 4x4 gate to the contracted two-site tensor
    /// currently held in `self.scratch_theta`, then SVD-split back into `left_site` and
    /// `left_site + 1`. Passing `None` reshapes the identity without 4x4 multiplies.
    pub(super) fn split_contracted_two_site(
        &mut self,
        gate: Option<&[[Complex64; 4]; 4]>,
        left_site: usize,
        weight: WeightSide,
        maintained: bool,
    ) -> Result<bool> {
        let right_site = left_site + 1;
        let bl = self.sites[left_site].bond_left;
        #[cfg(feature = "parallel")]
        let bond_mid = self.sites[left_site].bond_right;
        let br = self.sites[right_site].bond_right;
        let chunk_size = 4 * br;

        // 2 & 3. Apply gate and reshape directly into column-major M (rows = bl*2, cols = 2*br):
        //    M[(α*2+i'), (j'*br+β)] = Σ_{i,j} G[i'2+j', i2+j] · Θ[α,i,j,β]
        let theta = &self.scratch_theta[..bl * chunk_size];
        let rows = bl * 2;
        let cols = 2 * br;
        let mat = scratch_slice(&mut self.scratch_mat, rows * cols);

        #[cfg(feature = "parallel")]
        let parallel =
            !crate::backend::serial_kernels() && bl >= MIN_BOND_FOR_PAR && br >= MIN_BOND_FOR_PAR;
        #[cfg(not(feature = "parallel"))]
        let parallel = false;

        match gate {
            Some(g) => {
                let g = *g;
                if parallel {
                    #[cfg(feature = "parallel")]
                    mat.par_chunks_mut(rows).enumerate().for_each(|(c, col)| {
                        let jp = c / br;
                        let beta = c % br;
                        let g0 = g[jp];
                        let g1 = g[2 + jp];
                        for alpha in 0..bl {
                            let base = alpha * chunk_size + beta;
                            let z00 = theta[base];
                            let z01 = theta[base + br];
                            let z10 = theta[base + 2 * br];
                            let z11 = theta[base + 3 * br];
                            col[alpha * 2] = g0[0] * z00 + g0[1] * z01 + g0[2] * z10 + g0[3] * z11;
                            col[alpha * 2 + 1] =
                                g1[0] * z00 + g1[1] * z01 + g1[2] * z10 + g1[3] * z11;
                        }
                    });
                } else {
                    let (col0, col1) = mat.split_at_mut(br * rows);
                    const TILE: usize = 16;
                    for a0 in (0..bl).step_by(TILE) {
                        let a_end = (a0 + TILE).min(bl);
                        for b0 in (0..br).step_by(TILE) {
                            let b_end = (b0 + TILE).min(br);
                            for alpha in a0..a_end {
                                let base = alpha * chunk_size;
                                let t00 = &theta[base..base + br];
                                let t01 = &theta[base + br..base + 2 * br];
                                let t10 = &theta[base + 2 * br..base + 3 * br];
                                let t11 = &theta[base + 3 * br..base + 4 * br];
                                let r0 = alpha * 2;
                                for beta in b0..b_end {
                                    let (z00, z01, z10, z11) =
                                        (t00[beta], t01[beta], t10[beta], t11[beta]);
                                    let off = beta * rows + r0;
                                    col0[off] = g[0][0] * z00
                                        + g[0][1] * z01
                                        + g[0][2] * z10
                                        + g[0][3] * z11;
                                    col0[off + 1] = g[2][0] * z00
                                        + g[2][1] * z01
                                        + g[2][2] * z10
                                        + g[2][3] * z11;
                                    col1[off] = g[1][0] * z00
                                        + g[1][1] * z01
                                        + g[1][2] * z10
                                        + g[1][3] * z11;
                                    col1[off + 1] = g[3][0] * z00
                                        + g[3][1] * z01
                                        + g[3][2] * z10
                                        + g[3][3] * z11;
                                }
                            }
                        }
                    }
                }
            }
            None => {
                if parallel {
                    #[cfg(feature = "parallel")]
                    mat.par_chunks_mut(rows).enumerate().for_each(|(c, col)| {
                        let jp = c / br;
                        let beta = c % br;
                        for alpha in 0..bl {
                            let base = alpha * chunk_size + beta;
                            col[alpha * 2] = theta[base + jp * br];
                            col[alpha * 2 + 1] = theta[base + (2 + jp) * br];
                        }
                    });
                } else {
                    let (col0, col1) = mat.split_at_mut(br * rows);
                    const TILE: usize = 16;
                    for a0 in (0..bl).step_by(TILE) {
                        let a_end = (a0 + TILE).min(bl);
                        for b0 in (0..br).step_by(TILE) {
                            let b_end = (b0 + TILE).min(br);
                            for alpha in a0..a_end {
                                let base = alpha * chunk_size;
                                let t00 = &theta[base..base + br];
                                let t01 = &theta[base + br..base + 2 * br];
                                let t10 = &theta[base + 2 * br..base + 3 * br];
                                let t11 = &theta[base + 3 * br..base + 4 * br];
                                let r0 = alpha * 2;
                                for beta in b0..b_end {
                                    let off = beta * rows + r0;
                                    col0[off] = t00[beta];
                                    col0[off + 1] = t10[beta];
                                    col1[off] = t01[beta];
                                    col1[off + 1] = t11[beta];
                                }
                            }
                        }
                    }
                }
            }
        }

        #[cfg(feature = "gpu")]
        let used_gpu_svd = if let Some(gpu) = self.gpu.as_ref()
            && rows * cols >= crate::gpu::mps_svd_min_elems()
        {
            let ok = gpu.try_svd_complex(
                &self.scratch_mat[..rows * cols],
                rows,
                cols,
                &mut self.svd.result.u,
                &mut self.svd.result.s,
                &mut self.svd.result.vt,
            )?;
            if ok {
                self.svd.result.u_rows = rows;
                self.svd.result.vt_cols = cols;
            }
            ok
        } else {
            false
        };
        #[cfg(not(feature = "gpu"))]
        let used_gpu_svd = false;

        #[cfg(feature = "parallel")]
        if !used_gpu_svd {
            let mut left_data = std::mem::take(&mut self.sites[left_site].data);
            let mut right_data = std::mem::take(&mut self.sites[right_site].data);
            if let Some((chi_new, actual_weight)) = try_full_rank_no_svd(
                &mut self.svd,
                &self.scratch_mat[..rows * cols],
                (rows, cols, bond_mid),
                self.svd_epsilon,
                self.max_bond_dim,
                (&mut left_data, &mut right_data),
            ) {
                self.sites[left_site] = SiteTensor {
                    bond_left: bl,
                    bond_right: chi_new,
                    data: left_data,
                };
                self.sites[right_site] = SiteTensor {
                    bond_left: chi_new,
                    bond_right: br,
                    data: right_data,
                };
                self.bond_high_water = self.bond_high_water.max(chi_new);
                if maintained {
                    self.center = Some(match actual_weight {
                        WeightSide::Right => right_site,
                        WeightSide::Left => left_site,
                    });
                }
                return Ok(true);
            }
            self.sites[left_site].data = left_data;
            self.sites[right_site].data = right_data;
        }

        #[cfg(feature = "parallel")]
        if !used_gpu_svd
            && maintained
            && let Some((chi_new, actual_weight)) = try_gram_evd_factor(
                &mut self.svd,
                &self.scratch_mat[..rows * cols],
                (rows, cols, bond_mid),
                weight,
                self.svd_epsilon,
                self.max_bond_dim,
            )
        {
            self.record_svd_truncation(chi_new);
            self.check_min_fidelity()?;

            let mut left_data = std::mem::take(&mut self.sites[left_site].data);
            let mut right_data = std::mem::take(&mut self.sites[right_site].data);
            write_gram_evd_sites(
                &self.svd,
                &self.scratch_mat[..rows * cols],
                rows,
                cols,
                chi_new,
                actual_weight,
                (&mut left_data, &mut right_data),
            );
            self.sites[left_site] = SiteTensor {
                bond_left: bl,
                bond_right: chi_new,
                data: left_data,
            };
            self.sites[right_site] = SiteTensor {
                bond_left: chi_new,
                bond_right: br,
                data: right_data,
            };
            self.bond_high_water = self.bond_high_water.max(chi_new);
            self.center = Some(match actual_weight {
                WeightSide::Right => right_site,
                WeightSide::Left => left_site,
            });
            return Ok(true);
        }

        if !used_gpu_svd {
            svd_with_workspace(&mut self.svd, &self.scratch_mat[..rows * cols], rows, cols);
        }
        let chi_new = truncated_svd_rank(&self.svd.result.s, self.svd_epsilon, self.max_bond_dim);
        if !maintained && discards_resolvable_weight(&self.svd.result.s, chi_new) {
            return Ok(false);
        }
        self.record_svd_truncation(chi_new);
        self.check_min_fidelity()?;

        // A[k] has shape (bl, 2, chi_new) and A[k+1] shape (chi_new, 2, br).
        // U is column-major, U[col * rows + row]; V† is row-major,
        // Vt[row * cols + col]. Whichever side takes diag(S) carries the
        // weight, and the other comes out an isometry. Both sites are written
        // back through the buffers they already own, so a chain at a steady
        // bond allocates nothing per gate.
        let mut left_data = std::mem::take(&mut self.sites[left_site].data);
        let mut right_data = std::mem::take(&mut self.sites[right_site].data);
        let svd_result = &self.svd.result;
        match weight {
            WeightSide::Right => {
                fill_isometry_site_data(
                    &mut left_data,
                    &svd_result.u,
                    svd_result.u_rows,
                    bl,
                    chi_new,
                );
                fill_scaled_vt_data(&mut right_data, svd_result, chi_new, 2, br);
            }
            WeightSide::Left => {
                fill_scaled_u_site_data(&mut left_data, svd_result, bl, chi_new);
                fill_vt_site_data(&mut right_data, svd_result, chi_new, 2, br);
            }
        }

        self.sites[left_site] = SiteTensor {
            bond_left: bl,
            bond_right: chi_new,
            data: left_data,
        };
        self.sites[right_site] = SiteTensor {
            bond_left: chi_new,
            bond_right: br,
            data: right_data,
        };
        self.bond_high_water = self.bond_high_water.max(chi_new);
        if maintained {
            self.center = Some(match weight {
                WeightSide::Right => right_site,
                WeightSide::Left => left_site,
            });
        }
        Ok(true)
    }

    pub(super) fn apply_two_qubit_gate(
        &mut self,
        gate: &[[Complex64; 4]; 4],
        q0: usize,
        q1: usize,
    ) -> Result<()> {
        let p0 = self.site_for_logical(q0);
        let p1 = self.site_for_logical(q1);
        let k = p0.min(p1);
        let m = p0.max(p1);
        let left_is_first = p0 < p1;

        if m - k == 1 {
            self.apply_adjacent_two_qubit(gate, k, left_is_first)?;
        } else {
            self.apply_routed_two_qubit_gate(gate, k, m, left_is_first)?;
        }
        Ok(())
    }

    /// Apply `instructions` in order, except that a run of two-qubit gates on
    /// adjacent, disjoint site pairs with increasing left sites enters from
    /// whichever end the recorded center is nearer. The gates of such a run
    /// commute, and the walk crosses the run once from either end, so the
    /// choice moves the entry cost and nothing else: on a brick layer that is
    /// one step against the width of the chain. A run is counted in gate
    /// entries by [`pair_entries`], so it spans instruction boundaries and
    /// reaches into `Multi2q` and `BatchRzz` lists, which is how fusion
    /// delivers a brick layer; an instruction without entries, a measurement
    /// or a barrier included, ends the run where it stands.
    pub(super) fn apply_by_center(&mut self, instructions: &[Instruction]) -> Result<()> {
        let (mut i, mut k) = (0, 0);
        while i < instructions.len() {
            if pair_entries(&instructions[i]) == 0 {
                self.apply(&instructions[i])?;
                i += 1;
                continue;
            }
            if k == 0 {
                match &instructions[i] {
                    Instruction::Gate {
                        gate: Gate::BatchRzz(data),
                        ..
                    } if self.batch_rzz_needs_routing(&data.edges) => {
                        self.apply_batch_rzz_scheduled(&data.edges)?;
                        i += 1;
                        continue;
                    }
                    Instruction::Gate {
                        gate: Gate::Multi2q(data),
                        ..
                    } if self.multi2q_needs_routing(&data.gates) => {
                        self.apply_multi2q_scheduled(&data.gates)?;
                        i += 1;
                        continue;
                    }
                    _ => {}
                }
            }
            let (mut ri, mut rk) = (i, k);
            let mut len = 0;
            let (mut first, mut last) = (0, 0);
            'scan: while ri < instructions.len() {
                let entries = pair_entries(&instructions[ri]);
                if entries == 0 {
                    break;
                }
                while rk < entries {
                    let (q0, q1) = pair_entry(&instructions[ri], rk);
                    let p0 = self.site_for_logical(q0);
                    let p1 = self.site_for_logical(q1);
                    let left = p0.min(p1);
                    if p0.abs_diff(p1) != 1 || (len > 0 && left < last + 2) {
                        break 'scan;
                    }
                    if len == 0 {
                        first = left;
                    }
                    last = left;
                    len += 1;
                    rk += 1;
                }
                ri += 1;
                rk = 0;
            }
            if len == 0 {
                self.apply_pair_entry(&instructions[i], k)?;
                k += 1;
                if k == pair_entries(&instructions[i]) {
                    i += 1;
                    k = 0;
                }
                continue;
            }
            if len > 1 && self.entry_steps(last) < self.entry_steps(first) {
                let (mut ii, mut kk) = (ri, rk);
                while (ii, kk) != (i, k) {
                    if kk == 0 {
                        ii -= 1;
                        kk = pair_entries(&instructions[ii]);
                    }
                    kk -= 1;
                    self.apply_pair_entry(&instructions[ii], kk)?;
                }
            } else {
                let (mut ii, mut kk) = (i, k);
                while (ii, kk) != (ri, rk) {
                    self.apply_pair_entry(&instructions[ii], kk)?;
                    kk += 1;
                    if kk == pair_entries(&instructions[ii]) {
                        ii += 1;
                        kk = 0;
                    }
                }
            }
            i = ri;
            k = rk;
        }
        Ok(())
    }

    /// Apply entry `k` of `instruction`, one of the [`pair_entries`] it owes.
    fn apply_pair_entry(&mut self, instruction: &Instruction, k: usize) -> Result<()> {
        match instruction {
            Instruction::Gate {
                gate: Gate::Multi2q(data),
                ..
            } => {
                let (q0, q1, mat) = &data.gates[k];
                self.apply_two_qubit_gate(mat, *q0, *q1)
            }
            Instruction::Gate {
                gate: Gate::BatchRzz(data),
                ..
            } => {
                let (q0, q1, theta) = data.edges[k];
                self.apply_two_qubit_gate(&Gate::Rzz(theta).matrix_4x4(), q0, q1)
            }
            Instruction::Gate {
                gate: Gate::Fused2q(mat),
                targets,
            } => self.apply_two_qubit_gate(mat, targets[0], targets[1]),
            Instruction::Gate { gate, targets } => {
                self.apply_two_qubit_gate(&gate.matrix_4x4(), targets[0], targets[1])
            }
            _ => unreachable!("an instruction without pair entries"),
        }
    }

    /// Steps [`Self::prepare_center`] walks to reach the pair at `left_site`.
    pub(super) fn entry_steps(&self, left_site: usize) -> usize {
        match self.center {
            Some(at) if at <= left_site => left_site - at,
            Some(at) => at - left_site - 1,
            None => 0,
        }
    }

    /// Apply BatchPhase via bubble routing: sweep control toward targets,
    /// applying each CU-phase+SWAP as a single 2-site operation. O(k) tensor
    /// ops instead of O(k²) for k non-adjacent phases.
    fn apply_batch_phase_bubble(
        &mut self,
        control: usize,
        phases: &[(usize, Complex64)],
    ) -> Result<()> {
        if phases.is_empty() {
            return Ok(());
        }

        let mut right: Vec<(usize, Complex64)> = Vec::new();
        let mut left: Vec<(usize, Complex64)> = Vec::new();
        for &(target, phase) in phases {
            if target > control {
                right.push((target, phase));
            } else if target < control {
                left.push((target, phase));
            }
        }
        right.sort_by_key(|&(t, _)| t);
        left.sort_by_key(|&(t, _)| std::cmp::Reverse(t));

        let swap_mat = Gate::Swap.matrix_4x4();

        // Right sweep: bubble control rightward
        if !right.is_empty() {
            let mut cur_pos = control;
            let last_idx = right.len() - 1;
            for (idx, &(target, phase)) in right.iter().enumerate() {
                while cur_pos + 1 < target {
                    self.apply_adjacent_two_qubit(&swap_mat, cur_pos, true)?;
                    cur_pos += 1;
                }
                if idx < last_idx {
                    let combined = cu_phase_swap_matrix(phase);
                    self.apply_adjacent_two_qubit(&combined, cur_pos, true)?;
                    cur_pos += 1;
                } else {
                    let mat = [[ONE, ZERO], [ZERO, phase]];
                    let g = crate::gates::cu_matrix_4x4(&mat);
                    self.apply_adjacent_two_qubit(&g, cur_pos, true)?;
                }
            }
            while cur_pos > control {
                cur_pos -= 1;
                self.apply_adjacent_two_qubit(&swap_mat, cur_pos, true)?;
            }
        }

        // Left sweep: bubble control leftward
        if !left.is_empty() {
            let mut cur_pos = control;
            let last_idx = left.len() - 1;
            for (idx, &(target, phase)) in left.iter().enumerate() {
                while cur_pos > target + 1 {
                    cur_pos -= 1;
                    self.apply_adjacent_two_qubit(&swap_mat, cur_pos, true)?;
                }
                if idx < last_idx {
                    let combined = cu_phase_swap_matrix(phase);
                    self.apply_adjacent_two_qubit(&combined, cur_pos - 1, true)?;
                    cur_pos -= 1;
                } else {
                    let mat = [[ONE, ZERO], [ZERO, phase]];
                    let g = crate::gates::cu_matrix_4x4(&mat);
                    self.apply_adjacent_two_qubit(&g, cur_pos - 1, false)?;
                }
            }
            while cur_pos < control {
                self.apply_adjacent_two_qubit(&swap_mat, cur_pos, true)?;
                cur_pos += 1;
            }
        }
        Ok(())
    }

    pub(super) fn dispatch_gate(&mut self, gate: &Gate, targets: &[usize]) -> Result<()> {
        match gate {
            Gate::Rzz(_) => {
                let g = gate.matrix_4x4();
                self.apply_two_qubit_gate(&g, targets[0], targets[1])?;
            }
            Gate::Cx => {
                let g = gate.matrix_4x4();
                self.apply_two_qubit_gate(&g, targets[0], targets[1])?;
            }
            Gate::Cz => {
                let g = gate.matrix_4x4();
                self.apply_two_qubit_gate(&g, targets[0], targets[1])?;
            }
            Gate::Swap => {
                let g = Gate::Swap.matrix_4x4();
                self.apply_two_qubit_gate(&g, targets[0], targets[1])?;
            }
            Gate::Cu(_) => {
                let g = gate.matrix_4x4();
                self.apply_two_qubit_gate(&g, targets[0], targets[1])?;
            }
            Gate::Mcu(data) => {
                let num_ctrl = data.num_controls as usize;
                let n = num_ctrl + 1;
                self.check_n_qubit_gate_matrix(n)?;
                let all_qubits: Vec<usize> = targets
                    .iter()
                    .map(|&qubit| self.site_for_logical(qubit))
                    .collect();
                let dim = 1usize << n;
                let gate_mat = mcu_matrix(num_ctrl, &data.mat);
                self.apply_n_qubit_gate(&gate_mat, dim, &all_qubits)?;
            }
            Gate::Unitary(data) => {
                let n = data.num_qubits();
                self.check_n_qubit_gate_matrix(n)?;
                let sites: Vec<usize> = targets
                    .iter()
                    .map(|&qubit| self.site_for_logical(qubit))
                    .collect();
                self.apply_n_qubit_gate(data.matrix(), 1 << n, &sites)?;
            }
            Gate::BatchPhase(data) => {
                if let [(target, phase)] = data.phases[..] {
                    let g = crate::gates::cu_matrix_4x4(&[[ONE, ZERO], [ZERO, phase]]);
                    self.apply_two_qubit_gate(&g, targets[0], target)?;
                } else {
                    let control = self.site_for_logical(targets[0]);
                    let phases: Vec<(usize, Complex64)> = data
                        .phases
                        .iter()
                        .map(|&(qubit, phase)| (self.site_for_logical(qubit), phase))
                        .collect();
                    self.apply_batch_phase_bubble(control, &phases)?;
                }
            }
            Gate::BatchRzz(data) => {
                if self.batch_rzz_needs_routing(&data.edges) {
                    self.apply_batch_rzz_scheduled(&data.edges)?;
                } else {
                    for &(q0, q1, theta) in &data.edges {
                        let g = Gate::Rzz(theta).matrix_4x4();
                        self.apply_two_qubit_gate(&g, q0, q1)?;
                    }
                }
            }
            Gate::DiagonalBatch(data) => {
                for entry in &data.entries {
                    if let Some((q, mat)) = entry.as_1q_matrix() {
                        self.apply_single_qubit_gate(self.site_for_logical(q), &mat);
                    } else if let Some((q0, q1, mat)) = entry.as_2q_matrix() {
                        self.apply_two_qubit_gate(&mat, q0, q1)?;
                    }
                }
            }
            Gate::MultiFused(data) => {
                for &(target, ref mat) in &data.gates {
                    self.apply_single_qubit_gate(self.site_for_logical(target), mat);
                }
            }
            Gate::Fused2q(mat) => {
                self.apply_two_qubit_gate(mat, targets[0], targets[1])?;
            }
            Gate::Multi2q(data) => {
                if self.multi2q_needs_routing(&data.gates) {
                    self.apply_multi2q_scheduled(&data.gates)?;
                } else {
                    for &(q0, q1, ref mat) in &data.gates {
                        self.apply_two_qubit_gate(mat, q0, q1)?;
                    }
                }
            }
            Gate::PauliRot(data) => {
                self.apply_pauli_rot(data.theta(), targets, data.axes())?;
            }
            Gate::MultiPauliRot(data) => {
                let mut err: Result<()> = Ok(());
                data.for_each_rotation(|theta, rot_targets, axes| {
                    if err.is_ok() {
                        err = self.apply_pauli_rot(theta, rot_targets, axes);
                    }
                });
                err?;
            }
            single_qubit => {
                let mat = single_qubit.matrix_2x2();
                self.apply_single_qubit_gate(self.site_for_logical(targets[0]), &mat);
            }
        }
        Ok(())
    }

    fn apply_pauli_rot(
        &mut self,
        theta: f64,
        targets: &[usize],
        axes: &[crate::pauli::PauliAxis],
    ) -> Result<()> {
        match axes.len() {
            0 => Ok(()),
            1 => {
                let gate = match axes[0] {
                    crate::pauli::PauliAxis::X => Gate::Rx(theta),
                    crate::pauli::PauliAxis::Y => Gate::Ry(theta),
                    crate::pauli::PauliAxis::Z => Gate::Rz(theta),
                };
                let mat = gate.matrix_2x2();
                self.apply_single_qubit_gate(self.site_for_logical(targets[0]), &mat);
                Ok(())
            }
            2 => {
                let mat = pauli_rot_2q_matrix(theta, axes[0], axes[1]);
                self.apply_two_qubit_gate(&mat, targets[0], targets[1])
            }
            _ => self.apply_pauli_rot_mpo(theta, targets, axes),
        }
    }

    fn apply_pauli_rot_mpo(
        &mut self,
        theta: f64,
        targets: &[usize],
        axes: &[crate::pauli::PauliAxis],
    ) -> Result<()> {
        let half = 0.5 * theta;
        let cos_half = half.cos();
        let sin_half = half.sin();
        if sin_half == 0.0 {
            if cos_half < 0.0
                && let Some(first_site) = self.sites.first_mut()
            {
                self.fresh_zero = false;
                for z in &mut first_site.data {
                    *z = -*z;
                }
            }
            return Ok(());
        }
        if cos_half == 0.0 {
            for (&q, &axis) in targets.iter().zip(axes) {
                let mat = match axis {
                    crate::pauli::PauliAxis::X => Gate::X.matrix_2x2(),
                    crate::pauli::PauliAxis::Y => Gate::Y.matrix_2x2(),
                    crate::pauli::PauliAxis::Z => Gate::Z.matrix_2x2(),
                };
                self.apply_single_qubit_gate(self.site_for_logical(q), &mat);
            }
            let phase = Complex64::new(0.0, -sin_half);
            let s0 = self.site_for_logical(targets[0]);
            for z in &mut self.sites[s0].data {
                *z *= phase;
            }
            return Ok(());
        }

        let mut site_paulis: Vec<(usize, super::MpsPauliAxis)> = targets
            .iter()
            .zip(axes)
            .map(|(&q, &axis)| {
                let mps_axis = match axis {
                    crate::pauli::PauliAxis::X => super::MpsPauliAxis::X,
                    crate::pauli::PauliAxis::Y => super::MpsPauliAxis::Y,
                    crate::pauli::PauliAxis::Z => super::MpsPauliAxis::Z,
                };
                (self.site_for_logical(q), mps_axis)
            })
            .collect();
        site_paulis.sort_unstable_by_key(|&(site, _)| site);

        let (first, last) = self.apply_pauli_rotation_mpo_uncompressed(
            &site_paulis,
            cos_half,
            Complex64::new(0.0, -sin_half),
        )?;
        self.compress_mpo_span_left_to_right(first, last)
    }

    /// Compress an uncompressed MPO span `[first..=last]` left to right by single-site
    /// SVD at each bond, advancing the orthogonality center from `first` to `last`.
    fn compress_mpo_span_left_to_right(&mut self, first: usize, last: usize) -> Result<()> {
        debug_assert_eq!(self.center, Some(first));
        for s in first..last {
            let bl = self.sites[s].bond_left;
            let br = self.sites[s].bond_right;
            let rows = bl * 2;
            let cols = br;
            let workspace = 5u128 * (rows as u128) * (cols as u128);
            if workspace > self.workspace_cap {
                return Err(crate::backend::workspace_allocation_error(
                    "mps",
                    "Pauli rotation MPO compression",
                    workspace,
                    &self.limits,
                ));
            }

            let mat = scratch_slice(&mut self.scratch_mat, rows * cols);
            let src = &self.sites[s].data;
            for r in 0..rows {
                let row_off = r * cols;
                for c in 0..cols {
                    mat[c * rows + r] = src[row_off + c];
                }
            }

            #[cfg(feature = "gpu")]
            let used_gpu_svd = if let Some(gpu) = self.gpu.as_ref()
                && rows * cols >= crate::gpu::mps_svd_min_elems()
            {
                let ok = gpu.try_svd_complex(
                    &self.scratch_mat[..rows * cols],
                    rows,
                    cols,
                    &mut self.svd.result.u,
                    &mut self.svd.result.s,
                    &mut self.svd.result.vt,
                )?;
                if ok {
                    self.svd.result.u_rows = rows;
                    self.svd.result.vt_cols = cols;
                }
                ok
            } else {
                false
            };
            #[cfg(not(feature = "gpu"))]
            let used_gpu_svd = false;

            if !used_gpu_svd {
                svd_with_workspace(&mut self.svd, &self.scratch_mat[..rows * cols], rows, cols);
            }

            let chi_new =
                truncated_svd_rank(&self.svd.result.s, self.svd_epsilon, self.max_bond_dim);
            self.record_svd_truncation(chi_new);
            self.check_min_fidelity()?;

            let mut left_data = std::mem::take(&mut self.sites[s].data);
            fill_isometry_site_data(
                &mut left_data,
                &self.svd.result.u,
                self.svd.result.u_rows,
                bl,
                chi_new,
            );
            self.sites[s] = SiteTensor {
                bond_left: bl,
                bond_right: chi_new,
                data: left_data,
            };

            fill_scaled_vt_data(&mut self.scratch_theta, &self.svd.result, chi_new, 1, cols);
            let next_br = self.sites[s + 1].bond_right;
            let next_cols = 2 * next_br;
            let needed = chi_new * next_cols;
            let dst = scratch_slice(&mut self.scratch_absorb, needed);
            gemm_nn(
                dst,
                &self.scratch_theta[..chi_new * cols],
                &self.sites[s + 1].data,
                chi_new,
                cols,
                next_cols,
            );
            self.scratch_absorb.truncate(needed);
            std::mem::swap(&mut self.sites[s + 1].data, &mut self.scratch_absorb);
            self.sites[s + 1].bond_left = chi_new;
            self.bond_high_water = self.bond_high_water.max(chi_new);
            self.center = Some(s + 1);
        }
        Ok(())
    }
}

pub(super) fn pauli_rot_2q_matrix(
    theta: f64,
    a0: crate::pauli::PauliAxis,
    a1: crate::pauli::PauliAxis,
) -> [[Complex64; 4]; 4] {
    let axis_mat = |a: crate::pauli::PauliAxis| match a {
        crate::pauli::PauliAxis::X => Gate::X.matrix_2x2(),
        crate::pauli::PauliAxis::Y => Gate::Y.matrix_2x2(),
        crate::pauli::PauliAxis::Z => Gate::Z.matrix_2x2(),
    };
    let p = crate::gates::kron_2x2(&axis_mat(a0), &axis_mat(a1));
    let half = 0.5 * theta;
    let cos = Complex64::new(half.cos(), 0.0);
    let minus_i_sin = Complex64::new(0.0, -half.sin());
    let mut out = [[ZERO; 4]; 4];
    for (r, row) in out.iter_mut().enumerate() {
        for (c, elem) in row.iter_mut().enumerate() {
            *elem = minus_i_sin * p[r][c];
        }
        row[r] += cos;
    }
    out
}

/// Two-qubit gate entries `instruction` contributes to a run of
/// [`MpsBackend::apply_by_center`]: one for a gate the adjacent kernel takes
/// whole, one per entry of a `Multi2q` or `BatchRzz`, none for anything else.
pub(super) fn pair_entries(instruction: &Instruction) -> usize {
    match instruction {
        Instruction::Gate { gate, .. } => match gate {
            Gate::Rzz(_) | Gate::Cx | Gate::Cz | Gate::Swap | Gate::Cu(_) | Gate::Fused2q(_) => 1,
            Gate::PauliRot(data) if data.axes().len() == 2 => 1,
            Gate::Multi2q(data) => data.gates.len(),
            Gate::BatchRzz(data) => data.edges.len(),
            _ => 0,
        },
        _ => 0,
    }
}

/// Logical qubits of entry `k` of `instruction`, one of the
/// [`pair_entries`] it owes.
fn pair_entry(instruction: &Instruction, k: usize) -> (usize, usize) {
    match instruction {
        Instruction::Gate {
            gate: Gate::Multi2q(data),
            ..
        } => {
            let (q0, q1, _) = &data.gates[k];
            (*q0, *q1)
        }
        Instruction::Gate {
            gate: Gate::BatchRzz(data),
            ..
        } => {
            let (q0, q1, _) = data.edges[k];
            (q0, q1)
        }
        Instruction::Gate { targets, .. } => (targets[0], targets[1]),
        _ => unreachable!("an instruction without pair entries"),
    }
}
