//! Logical-sector boundary-MPS simulator for rotated planar surface codes under
//! coherent unitary (`Rx`, `Ry`, `Rz`) and exact CPTP amplitude damping (`T1`) noise.
//!
//! Contracts the dual-plaquette tensor network across the four CSS logical cosets with
//! log-norm tracking, paired with four-Pauli twirl Metropolis-Hastings syndrome sampling
//! and [`MatchingDecoder`] multi-round decoding.

use std::collections::VecDeque;

use num_complex::Complex64;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::error::{PrismError, Result};
use crate::qec::{DetectorErrorModel, MatchingDecoder};
use crate::sim::compiled::PackedShots;

mod bmps;
#[cfg(test)]
mod tests;

use bmps::{Bmps, BmpsWorkspace, ONE, ZERO};

const I_UNIT: Complex64 = Complex64::new(0.0, 1.0);

/// Largest rotated surface code distance admitted by [`CoherentSurfaceCode::new`].
pub const MAX_COHERENT_SURFACE_DISTANCE: usize = 15;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum StabKind {
    None,
    X,
    Z,
}

/// Rotated planar surface code geometry (`d` odd, `3 <= d <= 15`, `n = d^2` data qubits).
#[derive(Clone, Debug)]
pub struct CoherentSurfaceCode {
    d: usize,
    n: usize,
    m_x: usize,
    m_z: usize,
    plaq_kind: Vec<Vec<StabKind>>,
    x_stabs: Vec<Vec<usize>>,
    z_stabs: Vec<Vec<usize>>,
    x_destab: Vec<Vec<usize>>,
    z_destab: Vec<Vec<usize>>,
    z_logical: Vec<bool>,
    x_logical: Vec<bool>,
}

impl CoherentSurfaceCode {
    /// Construct a rotated planar surface code of odd distance `3 <= d <= 15`.
    pub fn new(distance: usize) -> Result<Self> {
        if !(3..=MAX_COHERENT_SURFACE_DISTANCE).contains(&distance) || distance.is_multiple_of(2) {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "coherent surface code distance must be odd in 3..={MAX_COHERENT_SURFACE_DISTANCE}, got {distance}"
                ),
            });
        }
        let d = distance;
        let n = d * d;
        let mut plaq_kind = vec![vec![StabKind::None; d + 1]; d + 1];
        let mut x_stabs = Vec::new();
        let mut z_stabs = Vec::new();

        for (pr_idx, row) in plaq_kind.iter_mut().enumerate() {
            let pr = pr_idx as isize - 1;
            for (pc_idx, cell) in row.iter_mut().enumerate() {
                let pc = pc_idx as isize - 1;
                let mut qubits = Vec::new();
                for dr in 0..=1isize {
                    for dc in 0..=1isize {
                        let r = pr + dr;
                        let c = pc + dc;
                        if r >= 0 && r < d as isize && c >= 0 && c < d as isize {
                            qubits.push((r as usize) * d + (c as usize));
                        }
                    }
                }
                let kind = if pr >= 0 && pr < (d as isize - 1) && pc >= 0 && pc < (d as isize - 1) {
                    if ((pr + pc) & 1) == 0 {
                        StabKind::X
                    } else {
                        StabKind::Z
                    }
                } else if (pr == -1 && pc >= 0 && pc < (d as isize - 1) && (pc & 1) == 1)
                    || (pr == (d as isize - 1) && pc >= 0 && pc < (d as isize - 1) && (pc & 1) == 0)
                {
                    StabKind::X
                } else if (pc == -1 && pr >= 0 && pr < (d as isize - 1) && (pr & 1) == 0)
                    || (pc == (d as isize - 1) && pr >= 0 && pr < (d as isize - 1) && (pr & 1) == 1)
                {
                    StabKind::Z
                } else {
                    StabKind::None
                };

                *cell = kind;
                match kind {
                    StabKind::X => x_stabs.push(qubits),
                    StabKind::Z => z_stabs.push(qubits),
                    StabKind::None => {}
                }
            }
        }

        let m_x = x_stabs.len();
        let m_z = z_stabs.len();
        debug_assert_eq!(m_x, (n - 1) / 2);
        debug_assert_eq!(m_z, (n - 1) / 2);

        let x_destab = build_destab_paths(n, &x_stabs);
        let z_destab = build_destab_paths(n, &z_stabs);

        let mut z_logical = vec![false; n];
        let mut x_logical = vec![false; n];
        for i in 0..d {
            z_logical[i] = true;
            x_logical[i * d] = true;
        }

        Ok(Self {
            d,
            n,
            m_x,
            m_z,
            plaq_kind,
            x_stabs,
            z_stabs,
            x_destab,
            z_destab,
            z_logical,
            x_logical,
        })
    }

    pub fn distance(&self) -> usize {
        self.d
    }

    pub fn num_qubits(&self) -> usize {
        self.n
    }

    pub fn num_x_stabilizers(&self) -> usize {
        self.m_x
    }

    pub fn num_z_stabilizers(&self) -> usize {
        self.m_z
    }

    /// Build a [`MatchingDecoder`] for `X` syndromes (detecting `Z` errors when
    /// `for_z_errors` is true) or `Z` syndromes (detecting `X` errors when false).
    pub fn build_matching_decoder(
        &self,
        for_z_errors: bool,
        p_phys: f64,
    ) -> Result<MatchingDecoder> {
        if !p_phys.is_finite() || p_phys <= 0.0 || p_phys >= 0.5 {
            return Err(PrismError::InvalidParameter {
                message: format!("physical error rate must lie in (0, 0.5), got {p_phys}"),
            });
        }
        let stabs = if for_z_errors {
            &self.x_stabs
        } else {
            &self.z_stabs
        };
        let logical = if for_z_errors {
            &self.x_logical
        } else {
            &self.z_logical
        };
        let mut q_to_stabs = vec![Vec::new(); self.n];
        for (si, qs) in stabs.iter().enumerate() {
            for &q in qs {
                q_to_stabs[q].push(si);
            }
        }
        let mut dem_text = String::new();
        for q in 0..self.n {
            if q_to_stabs[q].is_empty() {
                continue;
            }
            dem_text.push_str(&format!("error({p_phys:.8})"));
            for &si in &q_to_stabs[q] {
                dem_text.push_str(&format!(" D{si}"));
            }
            if logical[q] {
                dem_text.push_str(" L0");
            }
            dem_text.push('\n');
        }
        let dem = DetectorErrorModel::from_text(&dem_text)?;
        MatchingDecoder::from_model(&dem)
    }

    fn canonical_rep(&self, s_x: &[bool], s_z: &[bool]) -> (Vec<bool>, Vec<bool>) {
        let mut e_z0 = vec![false; self.n];
        for (u, &bit) in s_x.iter().enumerate() {
            if bit {
                for &q in &self.x_destab[u] {
                    e_z0[q] = !e_z0[q];
                }
            }
        }
        let mut e_x0 = vec![false; self.n];
        for (v, &bit) in s_z.iter().enumerate() {
            if bit {
                for &q in &self.z_destab[v] {
                    e_x0[q] = !e_x0[q];
                }
            }
        }
        (e_x0, e_z0)
    }
}

fn build_destab_paths(n: usize, stabs: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let m = stabs.len();
    let mut q_to_stabs = vec![Vec::new(); n];
    for (si, qs) in stabs.iter().enumerate() {
        for &q in qs {
            q_to_stabs[q].push(si);
        }
    }
    let mut adj = vec![Vec::<(usize, usize)>::new(); m];
    let mut visited = vec![false; m];
    let mut paths = vec![Vec::new(); m];
    let mut queue = VecDeque::new();

    for (q, incident) in q_to_stabs.iter().enumerate() {
        if incident.len() == 1 {
            let s = incident[0];
            if !visited[s] {
                visited[s] = true;
                paths[s] = vec![q];
                queue.push_back(s);
            }
        } else if incident.len() == 2 {
            let (a, b) = (incident[0], incident[1]);
            adj[a].push((b, q));
            adj[b].push((a, q));
        }
    }
    while let Some(u) = queue.pop_front() {
        for &(v, q) in &adj[u] {
            if !visited[v] {
                visited[v] = true;
                let mut p = paths[u].clone();
                p.push(q);
                paths[v] = p;
                queue.push_back(v);
            }
        }
    }
    debug_assert!(paths.iter().all(|p| !p.is_empty()));
    paths
}

/// Identical data-qubit noise channel evaluated by [`CoherentSurfaceSimulator`].
#[derive(Clone, Copy, Debug)]
pub enum CoherentSurfaceNoise {
    /// Coherent single-qubit rotation `Rz(rz) * Ry(ry) * Rx(rx)` in radians.
    Unitary { rx: f64, ry: f64, rz: f64 },
    /// Arbitrary single-qubit unitary matrix in the computational basis.
    UnitaryMatrix([[Complex64; 2]; 2]),
    /// Coherent `Rz(rz)` rotation composed with full CPTP amplitude damping `T1(gamma)`.
    AmplitudeDampingRz { rz: f64, gamma: f64 },
}

/// Boundary-MPS contraction and sampling settings for [`CoherentSurfaceSimulator`].
#[derive(Clone, Copy, Debug)]
pub struct CoherentBmpsOptions {
    /// Maximum virtual bond dimension kept at each two-site SVD cut (default `16`).
    pub max_bond_dim: usize,
    /// Relative squared singular-value discard tolerance (default `1e-26`).
    pub svd_cutoff: f64,
    /// PRNG seed for Metropolis-Hastings sampling and memory trajectories (default `42`).
    pub seed: u64,
    /// Discarded burn-in proposals before collecting Metropolis-Hastings samples (default `200`).
    pub mh_burn_in: usize,
}

impl Default for CoherentBmpsOptions {
    fn default() -> Self {
        Self {
            max_bond_dim: 16,
            svd_cutoff: 1e-26,
            seed: 42,
            mh_burn_in: 200,
        }
    }
}

/// Unnormalized post-syndrome logical channel action returned by
/// [`CoherentSurfaceSimulator::logical_channel`].
#[derive(Clone, Copy, Debug)]
pub struct CoherentLogicalChannel {
    /// Unnormalized 2x2 logical density matrix `rho_tilde(s)` in the canonical syndrome basis.
    pub logical_density: [[Complex64; 2]; 2],
    /// Exact Born probability `Tr(rho_tilde(s))` of measuring the syndrome.
    pub syndrome_probability: f64,
    /// Exact 2x2 logical Kraus operator when the noise channel is unitary.
    pub kraus: Option<[[Complex64; 2]; 2]>,
}

/// Unbiased syndrome samples drawn through Metropolis-Hastings with a four-Pauli twirl proposal.
#[derive(Clone, Debug)]
pub struct CoherentSyndromeSamples {
    /// Sampled `(s_x, s_z)` stabilizer syndrome pairs.
    pub syndromes: Vec<(Vec<bool>, Vec<bool>)>,
    /// Fraction of post-burn-in proposals accepted.
    pub acceptance_rate: f64,
}

/// Multi-round MWPM-decoded coherent vs Pauli-twirled logical infidelity report.
#[derive(Clone, Debug)]
pub struct CoherentMultiRoundReport {
    pub rounds: usize,
    pub shots: usize,
    /// Kish effective sample size of the importance weights at the final round.
    pub effective_sample_size: f64,
    /// Mean coherent logical infidelity after rounds `1..=rounds`.
    pub coherent_infidelity_by_round: Vec<f64>,
    /// Mean Pauli-twirled logical infidelity after rounds `1..=rounds`.
    pub twirled_infidelity_by_round: Vec<f64>,
}

#[derive(Clone, Copy, Debug)]
enum PreparedNoise {
    Unitary {
        pauli: [Complex64; 4],
        twirl_probs: [f64; 4],
    },
    AmplitudeDampingRz {
        chi_0: [[Complex64; 2]; 2],
        chi_1: [[Complex64; 2]; 2],
        twirl_probs: [f64; 4],
    },
}

/// Logical-sector boundary-MPS simulator for rotated planar surface codes.
#[derive(Clone, Debug)]
pub struct CoherentSurfaceSimulator {
    code: CoherentSurfaceCode,
    noise: PreparedNoise,
    options: CoherentBmpsOptions,
}

impl CoherentSurfaceSimulator {
    /// Validate `noise` and `options` and construct a simulator over `code`.
    pub fn new(
        code: CoherentSurfaceCode,
        noise: CoherentSurfaceNoise,
        options: CoherentBmpsOptions,
    ) -> Result<Self> {
        if options.max_bond_dim == 0 {
            return Err(PrismError::InvalidParameter {
                message: "max_bond_dim must be at least 1".into(),
            });
        }
        if !options.svd_cutoff.is_finite() || options.svd_cutoff < 0.0 {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "svd_cutoff must be finite and non-negative, got {}",
                    options.svd_cutoff
                ),
            });
        }
        let prepared = prepare_noise(noise)?;
        Ok(Self {
            code,
            noise: prepared,
            options,
        })
    }

    pub fn code(&self) -> &CoherentSurfaceCode {
        &self.code
    }

    pub fn options(&self) -> CoherentBmpsOptions {
        self.options
    }

    /// Evaluate the exact post-syndrome logical density matrix and Born probability for
    /// syndrome `(s_x, s_z)` acting on logical input density matrix `rho_in`.
    pub fn logical_channel(
        &self,
        s_x: &[bool],
        s_z: &[bool],
        rho_in: &[[Complex64; 2]; 2],
    ) -> Result<CoherentLogicalChannel> {
        self.validate_syndrome(s_x, s_z)?;
        validate_logical_density(rho_in)?;
        let mut ws = BmpsWorkspace::default();
        Ok(self.logical_channel_with_ws(s_x, s_z, rho_in, &mut ws))
    }

    /// Evaluate the four-Pauli twirl proposal probability `q(s_x, s_z)` for the channel.
    pub fn pauli_twirl_syndrome_probability(&self, s_x: &[bool], s_z: &[bool]) -> Result<f64> {
        self.validate_syndrome(s_x, s_z)?;
        let mut ws = BmpsWorkspace::default();
        Ok(eval_pauli4_twirl_prob_bmps(
            &self.code,
            s_x,
            s_z,
            &self.twirl_probs(),
            self.options.max_bond_dim,
            self.options.svd_cutoff,
            &mut ws,
        ))
    }

    /// Draw `samples` unbiased Born syndromes from `P(s | rho_in)` using independent
    /// four-Pauli twirl proposals and Metropolis-Hastings acceptance.
    pub fn sample_syndromes_mh(
        &self,
        rho_in: &[[Complex64; 2]; 2],
        samples: usize,
    ) -> Result<CoherentSyndromeSamples> {
        validate_logical_density(rho_in)?;
        if samples == 0 {
            return Err(PrismError::InvalidParameter {
                message: "samples must be at least 1".into(),
            });
        }
        let probs = self.twirl_probs();
        let mut rng = ChaCha8Rng::seed_from_u64(self.options.seed);
        let mut ws = BmpsWorkspace::default();

        let mut cur_sx = vec![false; self.code.m_x];
        let mut cur_sz = vec![false; self.code.m_z];
        let mut cur_w = self.importance_weight(&cur_sx, &cur_sz, rho_in, &probs, &mut ws);

        let burn = self.options.mh_burn_in;
        let mut accepted = 0usize;
        let mut out = Vec::with_capacity(samples);

        for step in 0..(burn + samples) {
            let (psx, psz, _, _) = sample_pauli4_error(&self.code, &probs, &mut rng);
            let pw = self.importance_weight(&psx, &psz, rho_in, &probs, &mut ws);
            if cur_w == 0.0 || pw >= cur_w || rng.random::<f64>() < (pw / cur_w) {
                cur_sx = psx;
                cur_sz = psz;
                cur_w = pw;
                if step >= burn {
                    accepted += 1;
                }
            }
            if step >= burn {
                out.push((cur_sx.clone(), cur_sz.clone()));
            }
        }

        Ok(CoherentSyndromeSamples {
            syndromes: out,
            acceptance_rate: accepted as f64 / samples as f64,
        })
    }

    /// Simulate `rounds` un-postselected syndrome rounds decoded with [`MatchingDecoder`]
    /// over `shots` importance-sampled trajectories, comparing coherent vs Pauli-twirled
    /// logical infidelity against the pure target Bloch vector `target_bloch` (`||b|| = 1`).
    pub fn simulate_memory_rounds(
        &self,
        rho_in: &[[Complex64; 2]; 2],
        target_bloch: [f64; 3],
        rounds: usize,
        shots: usize,
    ) -> Result<CoherentMultiRoundReport> {
        validate_logical_density(rho_in)?;
        if rounds == 0 {
            return Err(PrismError::InvalidParameter {
                message: "rounds must be at least 1".into(),
            });
        }
        if shots == 0 {
            return Err(PrismError::InvalidParameter {
                message: "shots must be at least 1".into(),
            });
        }
        let b_norm =
            (target_bloch[0].powi(2) + target_bloch[1].powi(2) + target_bloch[2].powi(2)).sqrt();
        if !b_norm.is_finite() || (b_norm - 1.0).abs() > 1e-6 {
            return Err(PrismError::InvalidParameter {
                message: format!("target_bloch must have unit norm, got {b_norm}"),
            });
        }

        let probs = self.twirl_probs();
        let p_x = (probs[1] + probs[2]).clamp(1e-6, 0.49);
        let p_z = (probs[2] + probs[3]).clamp(1e-6, 0.49);
        let dec_z = self.code.build_matching_decoder(true, p_z)?;
        let dec_x = self.code.build_matching_decoder(false, p_x)?;

        let mut rng = ChaCha8Rng::seed_from_u64(self.options.seed);
        let mut ws = BmpsWorkspace::default();

        let mut coh_infid = vec![0.0_f64; rounds];
        let mut coh_w_sum = vec![0.0_f64; rounds];
        let mut twirl_infid = vec![0.0_f64; rounds];
        let mut ess_num = 0.0_f64;
        let mut ess_den = 0.0_f64;

        for _ in 0..shots {
            let mut rho_coh = *rho_in;
            let mut log_w = 0.0_f64;
            let mut twirl_rho = *rho_in;

            for r in 0..rounds {
                let (s_x, s_z, _, _) = sample_pauli4_error(&self.code, &probs, &mut rng);
                let q_prob = eval_pauli4_twirl_prob_bmps(
                    &self.code,
                    &s_x,
                    &s_z,
                    &probs,
                    self.options.max_bond_dim,
                    self.options.svd_cutoff,
                    &mut ws,
                )
                .max(1e-300);

                let ch = self.logical_channel_with_ws(&s_x, &s_z, &rho_coh, &mut ws);
                let p_coh = ch.syndrome_probability.max(1e-300);
                log_w += (p_coh / q_prob).ln();

                let mut rho_next = [
                    [
                        ch.logical_density[0][0] / p_coh,
                        ch.logical_density[0][1] / p_coh,
                    ],
                    [
                        ch.logical_density[1][0] / p_coh,
                        ch.logical_density[1][1] / p_coh,
                    ],
                ];

                let (e_x0, e_z0) = self.code.canonical_rep(&s_x, &s_z);
                let mut e_z0_log = false;
                let mut e_x0_log = false;
                for q in 0..self.code.n {
                    if e_z0[q] && self.code.x_logical[q] {
                        e_z0_log = !e_z0_log;
                    }
                    if e_x0[q] && self.code.z_logical[q] {
                        e_x0_log = !e_x0_log;
                    }
                }
                let corr_zl = decode_one_shot(&dec_z, &s_x)? ^ e_z0_log;
                let corr_xl = decode_one_shot(&dec_x, &s_z)? ^ e_x0_log;
                apply_logical_pauli_frame(&mut rho_next, corr_xl, corr_zl);
                rho_coh = rho_next;

                let (tw_xl, tw_zl) =
                    sample_twirled_residual_logical(&self.code, &probs, &dec_x, &dec_z, &mut rng)?;
                apply_logical_pauli_frame(&mut twirl_rho, tw_xl, tw_zl);

                let w = log_w.exp();
                coh_infid[r] += w * logical_infidelity(&rho_coh, target_bloch);
                coh_w_sum[r] += w;
                twirl_infid[r] += logical_infidelity(&twirl_rho, target_bloch);
                if r + 1 == rounds {
                    ess_num += w;
                    ess_den += w * w;
                }
            }
        }

        let coherent_infidelity_by_round = coh_infid
            .iter()
            .zip(&coh_w_sum)
            .map(|(&num, &den)| if den > 0.0 { num / den } else { 0.0 })
            .collect();
        let twirled_infidelity_by_round =
            twirl_infid.iter().map(|&sum| sum / shots as f64).collect();
        let effective_sample_size = (ess_num * ess_num) / ess_den.max(1e-300);

        Ok(CoherentMultiRoundReport {
            rounds,
            shots,
            effective_sample_size,
            coherent_infidelity_by_round,
            twirled_infidelity_by_round,
        })
    }

    fn validate_syndrome(&self, s_x: &[bool], s_z: &[bool]) -> Result<()> {
        if s_x.len() != self.code.m_x || s_z.len() != self.code.m_z {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "expected syndrome lengths ({}, {}), got ({}, {})",
                    self.code.m_x,
                    self.code.m_z,
                    s_x.len(),
                    s_z.len()
                ),
            });
        }
        Ok(())
    }

    fn twirl_probs(&self) -> [f64; 4] {
        match self.noise {
            PreparedNoise::Unitary { twirl_probs, .. }
            | PreparedNoise::AmplitudeDampingRz { twirl_probs, .. } => twirl_probs,
        }
    }

    fn importance_weight(
        &self,
        s_x: &[bool],
        s_z: &[bool],
        rho_in: &[[Complex64; 2]; 2],
        probs: &[f64; 4],
        ws: &mut BmpsWorkspace,
    ) -> f64 {
        let ch = self.logical_channel_with_ws(s_x, s_z, rho_in, ws);
        let p_exact = ch.syndrome_probability.max(0.0);
        let q_prop = eval_pauli4_twirl_prob_bmps(
            &self.code,
            s_x,
            s_z,
            probs,
            self.options.max_bond_dim,
            self.options.svd_cutoff,
            ws,
        )
        .max(1e-300);
        p_exact / q_prop
    }

    fn logical_channel_with_ws(
        &self,
        s_x: &[bool],
        s_z: &[bool],
        rho_in: &[[Complex64; 2]; 2],
        ws: &mut BmpsWorkspace,
    ) -> CoherentLogicalChannel {
        match self.noise {
            PreparedNoise::Unitary { pauli, .. } => {
                let k_mat = eval_unitary_kraus_bmps(
                    &self.code,
                    s_x,
                    s_z,
                    &pauli,
                    self.options.max_bond_dim,
                    self.options.svd_cutoff,
                    ws,
                );
                let rho = mat2_mul(&mat2_mul(&k_mat, rho_in), &mat2_dag(&k_mat));
                let prob = (rho[0][0] + rho[1][1]).re.max(0.0);
                CoherentLogicalChannel {
                    logical_density: rho,
                    syndrome_probability: prob,
                    kraus: Some(k_mat),
                }
            }
            PreparedNoise::AmplitudeDampingRz { chi_0, chi_1, .. } => {
                let rho = eval_cptp_t1_rz_bmps(
                    &self.code,
                    s_x,
                    s_z,
                    &chi_0,
                    &chi_1,
                    rho_in,
                    self.options.max_bond_dim,
                    self.options.svd_cutoff,
                    ws,
                );
                let prob = (rho[0][0] + rho[1][1]).re.max(0.0);
                CoherentLogicalChannel {
                    logical_density: rho,
                    syndrome_probability: prob,
                    kraus: None,
                }
            }
        }
    }
}

fn prepare_noise(noise: CoherentSurfaceNoise) -> Result<PreparedNoise> {
    match noise {
        CoherentSurfaceNoise::Unitary { rx, ry, rz } => {
            if !rx.is_finite() || !ry.is_finite() || !rz.is_finite() {
                return Err(PrismError::InvalidParameter {
                    message: "rotation angles must be finite".into(),
                });
            }
            let u = unitary_rz_ry_rx(rx, ry, rz);
            let pauli = pauli_decomp_unitary(&u);
            let twirl_probs = pauli.map(|c| c.norm_sqr());
            Ok(PreparedNoise::Unitary { pauli, twirl_probs })
        }
        CoherentSurfaceNoise::UnitaryMatrix(u) => {
            for row in &u {
                for z in row {
                    if !z.re.is_finite() || !z.im.is_finite() {
                        return Err(PrismError::InvalidParameter {
                            message: "unitary matrix entries must be finite".into(),
                        });
                    }
                }
            }
            let prod = mat2_mul(&mat2_dag(&u), &u);
            let err = (prod[0][0] - ONE)
                .norm()
                .max(prod[0][1].norm())
                .max(prod[1][0].norm())
                .max((prod[1][1] - ONE).norm());
            if err > 1e-8 {
                return Err(PrismError::InvalidParameter {
                    message: format!("matrix is not unitary (||U^dag U - I|| = {err:.3e})"),
                });
            }
            let pauli = pauli_decomp_unitary(&u);
            let twirl_probs = pauli.map(|c| c.norm_sqr());
            Ok(PreparedNoise::Unitary { pauli, twirl_probs })
        }
        CoherentSurfaceNoise::AmplitudeDampingRz { rz, gamma } => {
            if !rz.is_finite() || !gamma.is_finite() || !(0.0..=1.0).contains(&gamma) {
                return Err(PrismError::InvalidParameter {
                    message: format!(
                        "AmplitudeDampingRz requires finite rz and gamma in [0, 1], got rz={rz}, gamma={gamma}"
                    ),
                });
            }
            let e_m = Complex64::new((0.5 * rz).cos(), -(0.5 * rz).sin());
            let e_p = Complex64::new((0.5 * rz).cos(), (0.5 * rz).sin());
            let s1g = (1.0 - gamma).sqrt();
            let c0_i = 0.5 * (e_m + s1g * e_p);
            let c0_z = 0.5 * (e_m - s1g * e_p);
            let chi_0 = [
                [c0_i * c0_i.conj(), c0_i * c0_z.conj()],
                [c0_z * c0_i.conj(), c0_z * c0_z.conj()],
            ];
            let c1_sq = Complex64::new(0.25 * gamma, 0.0);
            let chi_1 = [[c1_sq, -c1_sq], [-c1_sq, c1_sq]];
            let twirl_probs = [c0_i.norm_sqr(), 0.25 * gamma, 0.25 * gamma, c0_z.norm_sqr()];
            Ok(PreparedNoise::AmplitudeDampingRz {
                chi_0,
                chi_1,
                twirl_probs,
            })
        }
    }
}

fn validate_logical_density(rho: &[[Complex64; 2]; 2]) -> Result<()> {
    for row in rho {
        for z in row {
            if !z.re.is_finite() || !z.im.is_finite() {
                return Err(PrismError::InvalidParameter {
                    message: "logical density matrix entries must be finite".into(),
                });
            }
        }
    }
    let tr = rho[0][0] + rho[1][1];
    if (tr.re - 1.0).abs() > 1e-6 || tr.im.abs() > 1e-6 {
        return Err(PrismError::InvalidParameter {
            message: format!("logical density matrix must have trace 1, got {tr}"),
        });
    }
    if (rho[0][1] - rho[1][0].conj()).norm() > 1e-6 {
        return Err(PrismError::InvalidParameter {
            message: "logical density matrix must be Hermitian".into(),
        });
    }
    Ok(())
}

fn unitary_rz_ry_rx(rx: f64, ry: f64, rz: f64) -> [[Complex64; 2]; 2] {
    let (sx, cx) = (0.5 * rx).sin_cos();
    let (sy, cy) = (0.5 * ry).sin_cos();
    let (sz, cz) = (0.5 * rz).sin_cos();
    let m_rx = [
        [Complex64::new(cx, 0.0), Complex64::new(0.0, -sx)],
        [Complex64::new(0.0, -sx), Complex64::new(cx, 0.0)],
    ];
    let m_ry = [
        [Complex64::new(cy, 0.0), Complex64::new(-sy, 0.0)],
        [Complex64::new(sy, 0.0), Complex64::new(cy, 0.0)],
    ];
    let m_rz = [
        [Complex64::new(cz, -sz), ZERO],
        [ZERO, Complex64::new(cz, sz)],
    ];
    mat2_mul(&m_rz, &mat2_mul(&m_ry, &m_rx))
}

fn pauli_decomp_unitary(u: &[[Complex64; 2]; 2]) -> [Complex64; 4] {
    let c_i = 0.5 * (u[0][0] + u[1][1]);
    let c_x = 0.5 * (u[0][1] + u[1][0]);
    let c_y = 0.5 * I_UNIT * (u[0][1] - u[1][0]);
    let c_z = 0.5 * (u[0][0] - u[1][1]);
    [c_i, c_x, c_y, c_z]
}

#[allow(clippy::too_many_arguments)]
fn contract_dual_plaquette_sector(
    code: &CoherentSurfaceCode,
    e_x0: &[bool],
    e_z0: &[bool],
    lx: usize,
    lz: usize,
    mut weight_for_qubit: impl FnMut(usize) -> [[Complex64; 2]; 2],
    chi_max: usize,
    svd_cutoff: f64,
    ws: &mut BmpsWorkspace,
) -> Complex64 {
    let d = code.d;
    let mut dims = [1usize; MAX_COHERENT_SURFACE_DISTANCE + 1];
    for (p, slot) in dims[..=d].iter_mut().enumerate() {
        *slot = usize::from(code.plaq_kind[p][0] != StabKind::None) + 1;
    }
    let mut bmps = Bmps::uniform(&dims[..=d]);

    let mut old_dims = [1usize; MAX_COHERENT_SURFACE_DISTANCE + 1];
    let mut new_dims = [1usize; MAX_COHERENT_SURFACE_DISTANCE + 1];
    for c in 0..d {
        bmps.right_canonicalize(ws);
        for p in 0..=d {
            old_dims[p] = usize::from(code.plaq_kind[p][c] != StabKind::None) + 1;
            new_dims[p] = usize::from(code.plaq_kind[p][c + 1] != StabKind::None) + 1;
        }

        bmps.expand_site(0, new_dims[0]);
        for r in 0..d {
            bmps.expand_site(r + 1, new_dims[r + 1]);
            let q = r * d + c;
            let base_a = u8::from(e_x0[q] ^ (lx == 1 && code.x_logical[q]));
            let base_b = u8::from(e_z0[q] ^ (lz == 1 && code.z_logical[q]));
            let w_ab = weight_for_qubit(q);

            let k_l0 = code.plaq_kind[r][c];
            let k_r0 = code.plaq_kind[r][c + 1];
            let k_l1 = code.plaq_kind[r + 1][c];
            let k_r1 = code.plaq_kind[r + 1][c + 1];

            let p_r = old_dims[r] * new_dims[r];
            let p_r1 = old_dims[r + 1] * new_dims[r + 1];
            let mut diag_w = [ZERO; 16];

            for ol0 in 0..old_dims[r] {
                for nr0 in 0..new_dims[r] {
                    let sr = ol0 * new_dims[r] + nr0;
                    let mut ax0 = base_a;
                    let mut bz0 = base_b;
                    if k_l0 == StabKind::X {
                        ax0 ^= ol0 as u8;
                    } else if k_l0 == StabKind::Z {
                        bz0 ^= ol0 as u8;
                    }
                    if k_r0 == StabKind::X {
                        ax0 ^= nr0 as u8;
                    } else if k_r0 == StabKind::Z {
                        bz0 ^= nr0 as u8;
                    }
                    for ol1 in 0..old_dims[r + 1] {
                        for nr1 in 0..new_dims[r + 1] {
                            let sr1 = ol1 * new_dims[r + 1] + nr1;
                            let mut ax = ax0;
                            let mut bz = bz0;
                            if k_l1 == StabKind::X {
                                ax ^= ol1 as u8;
                            } else if k_l1 == StabKind::Z {
                                bz ^= ol1 as u8;
                            }
                            if k_r1 == StabKind::X {
                                ax ^= nr1 as u8;
                            } else if k_r1 == StabKind::Z {
                                bz ^= nr1 as u8;
                            }
                            diag_w[sr * p_r1 + sr1] = w_ab[ax as usize][bz as usize];
                        }
                    }
                }
            }

            bmps.apply_diag_2site_and_trace(
                r,
                old_dims[r],
                new_dims[r],
                old_dims[r + 1],
                new_dims[r + 1],
                r == d - 1,
                &diag_w[..p_r * p_r1],
                chi_max,
                svd_cutoff,
                ws,
            );
        }
    }
    bmps.contract_all_ones()
}

fn eval_unitary_kraus_bmps(
    code: &CoherentSurfaceCode,
    s_x: &[bool],
    s_z: &[bool],
    u_pauli: &[Complex64; 4],
    chi_max: usize,
    svd_cutoff: f64,
    ws: &mut BmpsWorkspace,
) -> [[Complex64; 2]; 2] {
    let (e_x0, e_z0) = code.canonical_rep(s_x, s_z);
    let mut overlap = 0usize;
    for q in 0..code.n {
        if e_x0[q] && e_z0[q] {
            overlap ^= 1;
        }
    }
    let global_sign = if overlap != 0 { -ONE } else { ONE };

    let mut coeffs = [[ZERO; 2]; 2];
    for (lx, coeff_row) in coeffs.iter_mut().enumerate() {
        for (lz, coeff_slot) in coeff_row.iter_mut().enumerate() {
            let amp = contract_dual_plaquette_sector(
                code,
                &e_x0,
                &e_z0,
                lx,
                lz,
                |q| {
                    let sgn_x = if e_z0[q] { -ONE } else { ONE };
                    [
                        [u_pauli[0], u_pauli[3]],
                        [u_pauli[1] * sgn_x, u_pauli[2] * I_UNIT * sgn_x],
                    ]
                },
                chi_max,
                svd_cutoff,
                ws,
            );
            *coeff_slot = global_sign * amp;
        }
    }

    let (a00, a01, a10, a11) = (coeffs[0][0], coeffs[0][1], coeffs[1][0], coeffs[1][1]);
    [[a00 + a01, a10 - a11], [a10 + a11, a00 - a01]]
}

#[allow(clippy::too_many_arguments)]
fn eval_cptp_t1_rz_bmps(
    code: &CoherentSurfaceCode,
    s_x: &[bool],
    s_z: &[bool],
    chi_0: &[[Complex64; 2]; 2],
    chi_1: &[[Complex64; 2]; 2],
    rho_in: &[[Complex64; 2]; 2],
    chi_max: usize,
    svd_cutoff: f64,
    ws: &mut BmpsWorkspace,
) -> [[Complex64; 2]; 2] {
    let d = code.d;
    let (e_x0, e_z0) = code.canonical_rep(s_x, s_z);
    let site_dim = |k: StabKind| match k {
        StabKind::None => 1,
        StabKind::X => 2,
        StabKind::Z => 4,
    };

    let mut init_dims = [1usize; MAX_COHERENT_SURFACE_DISTANCE + 1];
    for (p, slot) in init_dims[..=d].iter_mut().enumerate() {
        *slot = site_dim(code.plaq_kind[p][0]);
    }
    let mut old_dims = [1usize; MAX_COHERENT_SURFACE_DISTANCE + 1];
    let mut new_dims = [1usize; MAX_COHERENT_SURFACE_DISTANCE + 1];

    let mut lam = [[[ZERO; 2]; 2]; 2];
    for (lx, lam_x) in lam.iter_mut().enumerate() {
        for (lz, lam_xz) in lam_x.iter_mut().enumerate() {
            for (lzp, lam_slot) in lam_xz.iter_mut().enumerate() {
                let mut bmps = Bmps::uniform(&init_dims[..=d]);

                for c in 0..d {
                    bmps.right_canonicalize(ws);
                    for p in 0..=d {
                        old_dims[p] = site_dim(code.plaq_kind[p][c]);
                        new_dims[p] = site_dim(code.plaq_kind[p][c + 1]);
                    }

                    bmps.expand_site(0, new_dims[0]);
                    for r in 0..d {
                        bmps.expand_site(r + 1, new_dims[r + 1]);
                        let q = r * d + c;
                        let base_a = u8::from(e_x0[q] ^ (lx == 1 && code.x_logical[q]));
                        let base_b = u8::from(e_z0[q] ^ (lz == 1 && code.z_logical[q]));
                        let base_bp = u8::from(e_z0[q] ^ (lzp == 1 && code.z_logical[q]));

                        let k_l0 = code.plaq_kind[r][c];
                        let k_r0 = code.plaq_kind[r][c + 1];
                        let k_l1 = code.plaq_kind[r + 1][c];
                        let k_r1 = code.plaq_kind[r + 1][c + 1];

                        let p_r = old_dims[r] * new_dims[r];
                        let p_r1 = old_dims[r + 1] * new_dims[r + 1];
                        let mut diag_w = [ZERO; 256];

                        for ol0 in 0..old_dims[r] {
                            for nr0 in 0..new_dims[r] {
                                let sr = ol0 * new_dims[r] + nr0;
                                let mut a0 = base_a;
                                let mut b0 = base_b;
                                let mut bp0 = base_bp;
                                match k_l0 {
                                    StabKind::X => a0 ^= ol0 as u8,
                                    StabKind::Z => {
                                        b0 ^= (ol0 & 1) as u8;
                                        bp0 ^= ((ol0 >> 1) & 1) as u8;
                                    }
                                    StabKind::None => {}
                                }
                                match k_r0 {
                                    StabKind::X => a0 ^= nr0 as u8,
                                    StabKind::Z => {
                                        b0 ^= (nr0 & 1) as u8;
                                        bp0 ^= ((nr0 >> 1) & 1) as u8;
                                    }
                                    StabKind::None => {}
                                }
                                for ol1 in 0..old_dims[r + 1] {
                                    for nr1 in 0..new_dims[r + 1] {
                                        let sr1 = ol1 * new_dims[r + 1] + nr1;
                                        let mut a = a0;
                                        let mut b = b0;
                                        let mut bp = bp0;
                                        match k_l1 {
                                            StabKind::X => a ^= ol1 as u8,
                                            StabKind::Z => {
                                                b ^= (ol1 & 1) as u8;
                                                bp ^= ((ol1 >> 1) & 1) as u8;
                                            }
                                            StabKind::None => {}
                                        }
                                        match k_r1 {
                                            StabKind::X => a ^= nr1 as u8,
                                            StabKind::Z => {
                                                b ^= (nr1 & 1) as u8;
                                                bp ^= ((nr1 >> 1) & 1) as u8;
                                            }
                                            StabKind::None => {}
                                        }
                                        diag_w[sr * p_r1 + sr1] = if a == 0 {
                                            chi_0[b as usize][bp as usize]
                                        } else {
                                            chi_1[b as usize][bp as usize]
                                        };
                                    }
                                }
                            }
                        }

                        bmps.apply_diag_2site_and_trace(
                            r,
                            old_dims[r],
                            new_dims[r],
                            old_dims[r + 1],
                            new_dims[r + 1],
                            r == d - 1,
                            &diag_w[..p_r * p_r1],
                            chi_max,
                            svd_cutoff,
                            ws,
                        );
                    }
                }
                *lam_slot = bmps.contract_all_ones();
            }
        }
    }

    let pauli_xz = |lx: usize, lz: usize| -> [[Complex64; 2]; 2] {
        match (lx, lz) {
            (0, 0) => [[ONE, ZERO], [ZERO, ONE]],
            (0, 1) => [[ONE, ZERO], [ZERO, -ONE]],
            (1, 0) => [[ZERO, ONE], [ONE, ZERO]],
            _ => [[ZERO, -ONE], [ONE, ZERO]],
        }
    };
    let mut out = [[ZERO; 2]; 2];
    for (lx, lam_x) in lam.iter().enumerate() {
        for (lz, lam_xz) in lam_x.iter().enumerate() {
            let l_op = pauli_xz(lx, lz);
            for (lzp, &c) in lam_xz.iter().enumerate() {
                if c == ZERO {
                    continue;
                }
                let r_dag = mat2_dag(&pauli_xz(lx, lzp));
                let prod = mat2_mul(&mat2_mul(&l_op, rho_in), &r_dag);
                for i in 0..2 {
                    for j in 0..2 {
                        out[i][j] += c * prod[i][j];
                    }
                }
            }
        }
    }
    out
}

fn eval_pauli4_twirl_prob_bmps(
    code: &CoherentSurfaceCode,
    s_x: &[bool],
    s_z: &[bool],
    probs: &[f64; 4],
    chi_max: usize,
    svd_cutoff: f64,
    ws: &mut BmpsWorkspace,
) -> f64 {
    let (e_x0, e_z0) = code.canonical_rep(s_x, s_z);
    let w_ab = [
        [Complex64::new(probs[0], 0.0), Complex64::new(probs[3], 0.0)],
        [Complex64::new(probs[1], 0.0), Complex64::new(probs[2], 0.0)],
    ];
    let mut total = 0.0;
    for lx in 0..2usize {
        for lz in 0..2usize {
            total += contract_dual_plaquette_sector(
                code,
                &e_x0,
                &e_z0,
                lx,
                lz,
                |_| w_ab,
                chi_max,
                svd_cutoff,
                ws,
            )
            .re;
        }
    }
    total
}

fn sample_pauli4_error(
    code: &CoherentSurfaceCode,
    probs: &[f64; 4],
    rng: &mut ChaCha8Rng,
) -> (Vec<bool>, Vec<bool>, bool, bool) {
    let mut x_err = vec![false; code.n];
    let mut z_err = vec![false; code.n];
    let mut actual_xl = false;
    let mut actual_zl = false;
    for q in 0..code.n {
        let u: f64 = rng.random();
        if u < probs[0] {
            continue;
        } else if u < probs[0] + probs[1] {
            x_err[q] = true;
        } else if u < probs[0] + probs[1] + probs[2] {
            x_err[q] = true;
            z_err[q] = true;
        } else {
            z_err[q] = true;
        }
        if x_err[q] && code.z_logical[q] {
            actual_xl = !actual_xl;
        }
        if z_err[q] && code.x_logical[q] {
            actual_zl = !actual_zl;
        }
    }
    let s_x = code
        .x_stabs
        .iter()
        .map(|qs| qs.iter().fold(false, |acc, &q| acc ^ z_err[q]))
        .collect();
    let s_z = code
        .z_stabs
        .iter()
        .map(|qs| qs.iter().fold(false, |acc, &q| acc ^ x_err[q]))
        .collect();
    (s_x, s_z, actual_xl, actual_zl)
}

fn sample_twirled_residual_logical(
    code: &CoherentSurfaceCode,
    probs: &[f64; 4],
    dec_x: &MatchingDecoder,
    dec_z: &MatchingDecoder,
    rng: &mut ChaCha8Rng,
) -> Result<(bool, bool)> {
    let (s_x, s_z, actual_xl, actual_zl) = sample_pauli4_error(code, probs, rng);
    let res_zl = actual_zl ^ decode_one_shot(dec_z, &s_x)?;
    let res_xl = actual_xl ^ decode_one_shot(dec_x, &s_z)?;
    Ok((res_xl, res_zl))
}

fn decode_one_shot(dec: &MatchingDecoder, synd: &[bool]) -> Result<bool> {
    let m = synd.len();
    let words = m.div_ceil(64);
    let mut data = vec![0u64; words];
    for (i, &b) in synd.iter().enumerate() {
        if b {
            data[i >> 6] |= 1u64 << (i & 63);
        }
    }
    let packed = PackedShots::from_shot_major(data, 1, m);
    let pred = dec.decode_packed(&packed)?;
    Ok(pred.get_bit(0, 0))
}

fn apply_logical_pauli_frame(rho: &mut [[Complex64; 2]; 2], flip_x: bool, flip_z: bool) {
    if flip_z {
        rho[0][1] = -rho[0][1];
        rho[1][0] = -rho[1][0];
    }
    if flip_x {
        *rho = [[rho[1][1], rho[1][0]], [rho[0][1], rho[0][0]]];
    }
}

fn logical_infidelity(rho: &[[Complex64; 2]; 2], target_bloch: [f64; 3]) -> f64 {
    let bx = (rho[0][1] + rho[1][0]).re;
    let by = (rho[1][0] - rho[0][1]).im;
    let bz = (rho[0][0] - rho[1][1]).re;
    let fid = 0.5 * (1.0 + bx * target_bloch[0] + by * target_bloch[1] + bz * target_bloch[2]);
    (1.0 - fid).clamp(0.0, 1.0)
}

fn mat2_mul(a: &[[Complex64; 2]; 2], b: &[[Complex64; 2]; 2]) -> [[Complex64; 2]; 2] {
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

fn mat2_dag(a: &[[Complex64; 2]; 2]) -> [[Complex64; 2]; 2] {
    [
        [a[0][0].conj(), a[1][0].conj()],
        [a[0][1].conj(), a[1][1].conj()],
    ]
}

#[cfg(kani)]
mod kani_proofs {
    #[kani::proof]
    fn coherent_bmps_diag_index_in_bounds() {
        let pick_dim = |code: u8| -> usize {
            match code % 3 {
                0 => 1,
                1 => 2,
                _ => 4,
            }
        };
        let d_ol0 = pick_dim(kani::any());
        let d_nr0 = pick_dim(kani::any());
        let d_ol1 = pick_dim(kani::any());
        let d_nr1 = pick_dim(kani::any());

        let ol0: usize = kani::any();
        let nr0: usize = kani::any();
        let ol1: usize = kani::any();
        let nr1: usize = kani::any();
        kani::assume(ol0 < d_ol0 && nr0 < d_nr0 && ol1 < d_ol1 && nr1 < d_nr1);

        let p_r = d_ol0 * d_nr0;
        let p_r1 = d_ol1 * d_nr1;
        let sr = ol0 * d_nr0 + nr0;
        let sr1 = ol1 * d_nr1 + nr1;
        let idx = sr * p_r1 + sr1;

        assert!(p_r * p_r1 <= 256);
        assert!(idx < p_r * p_r1);
        assert!(idx < 256);
        if d_ol0 <= 2 && d_nr0 <= 2 && d_ol1 <= 2 && d_nr1 <= 2 {
            assert!(p_r * p_r1 <= 16);
            assert!(idx < 16);
        }
    }
}
