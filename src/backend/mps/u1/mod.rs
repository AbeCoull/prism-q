//! Symmetry-conserving (`U(1)^k` and `Z_2`) block-sparse parallel TEBD accelerator for
//! [`MpsBackend`].

mod detect;
mod detect_multi;
mod sample;
mod tebd;
mod tebd_canon;
mod tebd_multi;

pub(super) use sample::SymRightChain;

use super::{EXACT_DISCARD_BOUND, MpsBackend};
use crate::circuit::Instruction;
use crate::error::Result;
use detect::SiteMap;
use detect_multi::{MultiLayers, MultiSymPlan, SymPlan, detect_sym_prefix};
use tebd::U1WorkerScratch;
use tebd_multi::MultiSymMps;

/// Minimum chain width at which symmetry parallel TEBD runs on the global Rayon pool
/// instead of the narrow pool on performance cores. Below this width a layer has at most
/// 7 bonds, where stragglers on efficiency cores outweigh the extra threads.
#[cfg(feature = "parallel")]
const MIN_GLOBAL_POOL_U1_QUBITS: usize = 16;

/// Norm floor below which unnormalized Hastings TEBD recanonicalizes to prevent
/// floating-point underflow on deeply truncated chains.
const RECANON_NORM_FLOOR: f64 = 1e-4;

/// Dense chain and layout a symmetry-conserving prefix leaves behind.
struct SymRun {
    sites: Vec<super::SiteTensor>,
    exact_right_canon: bool,
    sym_chain: Option<SymRightChain>,
    logical_to_site: Vec<usize>,
    site_to_logical: Vec<usize>,
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SymmetrySummary {
    U1Single {
        consumed: usize,
    },
    U1Multi {
        consumed: usize,
        num_components: usize,
    },
    Z2 {
        consumed: usize,
        h_frame: bool,
        two_sector: bool,
    },
}

#[cfg(test)]
pub(super) fn detect_symmetry_summary(
    num_qubits: usize,
    instructions: &[Instruction],
) -> Option<SymmetrySummary> {
    let native: Vec<usize> = (0..num_qubits).collect();
    let layout = SiteMap {
        logical_to_site: &native,
        site_to_logical: &native,
    };
    let plan = detect_sym_prefix(layout, instructions)?;
    Some(match plan {
        SymPlan::U1Single(p) => SymmetrySummary::U1Single {
            consumed: p.consumed,
        },
        SymPlan::Multi(p) => match p.payload {
            MultiLayers::U1Multi { num_components, .. } => SymmetrySummary::U1Multi {
                consumed: p.consumed,
                num_components,
            },
            MultiLayers::Z2 {
                h_frame,
                ref init_frame,
                ..
            } => {
                const EPS_SQ: f64 = 1e-28;
                let two_sector = init_frame
                    .iter()
                    .any(|v| v[0].norm_sqr() > EPS_SQ && v[1].norm_sqr() > EPS_SQ);
                SymmetrySummary::Z2 {
                    consumed: p.consumed,
                    h_frame,
                    two_sector,
                }
            }
        },
    })
}

impl MpsBackend {
    /// Detect a leading symmetry-conserving (`U(1)^k` or `Z_2`) prefix from a freshly
    /// initialized `|0...0>` chain, evolve it through Hastings inversion-free block-sparse
    /// parallel TEBD, and materialize the resulting state into `self.sites`.
    ///
    /// Returns `Ok(Some(consumed))` when the symmetry path executed
    /// `instructions[..consumed]` (leaving `instructions[consumed..]` for the dense MPS
    /// path), or `Ok(None)` when the circuit does not qualify (leaving `self` untouched).
    /// The block-sparse state can need a wider bond than the dense chain (both parities of
    /// an input without definite parity take a sector each), so a prefix that truncated
    /// where the dense path would not is dropped as well.
    pub(super) fn try_apply_u1_prefix(
        &mut self,
        instructions: &[Instruction],
    ) -> Result<Option<usize>> {
        if !self.fresh_zero {
            return Ok(None);
        }
        let layout = SiteMap {
            logical_to_site: &self.logical_to_site,
            site_to_logical: &self.site_to_logical,
        };
        let Some(plan) = detect_sym_prefix(layout, instructions) else {
            return Ok(None);
        };
        #[cfg(debug_assertions)]
        debug_assert!(
            self.is_exact_zero_state(),
            "fresh_zero was true on a non-|0...0> MPS"
        );
        self.fresh_zero = false;

        let consumed = match &plan {
            SymPlan::U1Single(p) => p.consumed,
            SymPlan::Multi(p) => p.consumed,
        };
        let before = (
            self.truncation_discarded,
            self.truncation_angle,
            self.bond_high_water,
        );
        let run = self.execute_sym_plan(plan);
        let hit_cap = self.truncation_discarded > EXACT_DISCARD_BOUND
            && self.bond_high_water >= self.max_bond_dim;
        if (run.is_err() || hit_cap) && self.dense_path_fits_cap(&instructions[..consumed]) {
            (
                self.truncation_discarded,
                self.truncation_angle,
                self.bond_high_water,
            ) = before;
            return Ok(None);
        }
        let run = run?;
        self.sites = run.sites;
        self.logical_to_site = run.logical_to_site;
        self.site_to_logical = run.site_to_logical;
        self.center = run.exact_right_canon.then_some(0);
        self.sym_chain = run.sym_chain;
        Ok(Some(consumed))
    }

    fn execute_sym_plan(&mut self, plan: SymPlan) -> Result<SymRun> {
        #[cfg(feature = "parallel")]
        let use_narrow = self.num_qubits < MIN_GLOBAL_POOL_U1_QUBITS;

        Ok(match plan {
            SymPlan::U1Single(u1_plan) => {
                #[cfg(feature = "parallel")]
                let (sites, _, exact, sym) =
                    crate::backend::hybrid::on_narrow_pool(use_narrow, || {
                        self.execute_u1_plan(&u1_plan)
                    })?;
                #[cfg(not(feature = "parallel"))]
                let (sites, _, exact, sym) = self.execute_u1_plan(&u1_plan)?;
                SymRun {
                    sites,
                    exact_right_canon: exact,
                    sym_chain: Some(sym),
                    logical_to_site: u1_plan.final_logical_to_site,
                    site_to_logical: u1_plan.final_site_to_logical,
                }
            }
            SymPlan::Multi(multi_plan) => {
                #[cfg(feature = "parallel")]
                let (sites, _, exact, sym) =
                    crate::backend::hybrid::on_narrow_pool(use_narrow, || {
                        self.execute_multi_plan(&multi_plan)
                    })?;
                #[cfg(not(feature = "parallel"))]
                let (sites, _, exact, sym) = self.execute_multi_plan(&multi_plan)?;
                SymRun {
                    sites,
                    exact_right_canon: exact,
                    sym_chain: sym,
                    logical_to_site: multi_plan.final_logical_to_site,
                    site_to_logical: multi_plan.final_site_to_logical,
                }
            }
        })
    }

    fn alloc_symmetry_workspaces() -> Vec<U1WorkerScratch> {
        #[cfg(feature = "parallel")]
        let num_workers = rayon::current_num_threads().max(1);
        #[cfg(not(feature = "parallel"))]
        let num_workers = 1usize;

        (0..num_workers)
            .map(|_| U1WorkerScratch::default())
            .collect()
    }

    fn execute_multi_plan(
        &mut self,
        plan: &MultiSymPlan,
    ) -> Result<(Vec<super::SiteTensor>, usize, bool, Option<SymRightChain>)> {
        let mut workspaces = Self::alloc_symmetry_workspaces();

        match &plan.payload {
            MultiLayers::U1Multi {
                init_bits,
                init_site_comp,
                layers,
                post_diag,
                ..
            } => {
                let mut mps = MultiSymMps::from_u1_basis_bits(init_bits, init_site_comp);
                let exact_right_canon = self.run_symmetry_layers(
                    &mut mps,
                    layers,
                    &mut workspaces,
                    |m, layer, max_bond_dim, svd_epsilon, workspace_cap, limits, ws| {
                        m.apply_u1_multi_layer(
                            layer,
                            max_bond_dim,
                            svd_epsilon,
                            workspace_cap,
                            limits,
                            ws,
                        )
                    },
                    MultiSymMps::recanonicalize_exact,
                )?;
                for &(site, diag) in post_diag {
                    mps.apply_diag_1q(site, diag);
                }
                let sites =
                    mps.to_dense_sites(plan.global_phase, None, self.workspace_cap, &self.limits)?;
                let (right, site_comp) = mps.into_right_parts();
                Ok((
                    sites,
                    plan.consumed,
                    exact_right_canon,
                    Some(SymRightChain::u1_multi(
                        right,
                        site_comp,
                        !exact_right_canon,
                    )),
                ))
            }
            MultiLayers::Z2 {
                init_frame,
                layers,
                post_1q,
                ..
            } => {
                let (mut mps, init_phase) =
                    MultiSymMps::from_z2_product_state(init_frame, &mut workspaces)?;
                let exact_right_canon = self.run_symmetry_layers(
                    &mut mps,
                    layers,
                    &mut workspaces,
                    |m, layer, max_bond_dim, svd_epsilon, workspace_cap, limits, ws| {
                        m.apply_z2_layer(
                            layer,
                            max_bond_dim,
                            svd_epsilon,
                            workspace_cap,
                            limits,
                            ws,
                        )
                    },
                    MultiSymMps::recanonicalize_exact,
                )?;
                let sites = mps.to_dense_sites(
                    plan.global_phase * init_phase,
                    Some(post_1q),
                    self.workspace_cap,
                    &self.limits,
                )?;
                let center_zero = exact_right_canon && !mps.two_sector_right();
                let sym = if post_1q.iter().all(Option::is_none) {
                    let (right, _) = mps.into_right_parts();
                    Some(SymRightChain::z2(right, !exact_right_canon))
                } else {
                    None
                };
                Ok((sites, plan.consumed, center_zero, sym))
            }
        }
    }

    #[cfg(debug_assertions)]
    fn is_exact_zero_state(&self) -> bool {
        self.sites.len() == self.num_qubits
            && self.sites.iter().all(|s| {
                s.bond_left == 1
                    && s.bond_right == 1
                    && s.data.len() == 2
                    && s.data[0] == super::ONE
                    && s.data[1] == super::ZERO
            })
    }
}

#[cfg(test)]
mod tests {
    use super::detect::{U1Gate2q, U1Layer};
    use super::tebd::{U1Mps, U1WorkerScratch};
    use super::{SymmetrySummary, detect_symmetry_summary};
    use crate::backend::Backend;
    use crate::backend::mps::gates::pauli_rot_2q_matrix;
    use crate::backend::mps::{MpsBackend, ONE, ZERO};
    use crate::backend::statevector::StatevectorBackend;
    use crate::circuit::Circuit;
    use crate::gates::Gate;
    use crate::limits::ResolvedLimits;
    use crate::pauli::{PauliAxis, PauliTerm};
    use crate::{BackendKind, sim};
    use num_complex::Complex64;
    use rand::RngExt;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    /// Build a 2-qubit XXZ evolution gate `exp(-i * dt * (Jxy*(XX+YY) + Jz*ZZ))`.
    fn xxz_gate(dt: f64, jxy: f64, jz: f64) -> [[Complex64; 4]; 4] {
        let e_zz = Complex64::from_polar(1.0, -dt * jz);
        let e_opp = Complex64::from_polar(1.0, dt * jz);
        let c = (2.0 * dt * jxy).cos();
        let s = (2.0 * dt * jxy).sin();
        let diag_mid = e_opp * Complex64::new(c, 0.0);
        let off_mid = e_opp * Complex64::new(0.0, -s);
        [
            [e_zz, ZERO, ZERO, ZERO],
            [ZERO, diag_mid, off_mid, ZERO],
            [ZERO, off_mid, diag_mid, ZERO],
            [ZERO, ZERO, ZERO, e_zz],
        ]
    }

    fn build_xxz_circuit(n: usize, layers: usize, dt: f64, seed: u64, neel: bool) -> Circuit {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut c = Circuit::new(n, 0);
        if neel {
            for q in (1..n).step_by(2) {
                c.add_gate(Gate::X, &[q]);
            }
        }
        for layer in 0..layers {
            let start = layer % 2;
            for q in (start..n - 1).step_by(2) {
                let jxy = 0.7 + 0.6 * rng.random::<f64>();
                let jz = 0.4 + 0.8 * rng.random::<f64>();
                let mat = xxz_gate(dt, jxy, jz);
                c.add_gate(Gate::Fused2q(Box::new(mat)), &[q, q + 1]);
            }
            for q in 0..n {
                let hz = (rng.random::<f64>() - 0.5) * dt;
                c.add_gate(Gate::Rz(hz), &[q]);
            }
        }
        c
    }

    fn state_l2_diff(a: &[Complex64], b: &[Complex64]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| (*x - *y).norm_sqr())
            .sum::<f64>()
            .sqrt()
    }

    #[test]
    fn u1_xxz_untruncated_parity_vs_statevector() {
        for &seed in &[42u64, 0xDEAD_BEEF] {
            let circuit = build_xxz_circuit(12, 6, 0.25, seed, true);
            assert!(matches!(
                detect_symmetry_summary(circuit.num_qubits, &circuit.instructions),
                Some(SymmetrySummary::U1Single { .. })
            ));

            let mut sv = StatevectorBackend::new(seed);
            sv.init(circuit.num_qubits, 0).unwrap();
            sv.apply_instructions(&circuit.instructions).unwrap();
            let sv_amps = sv.export_statevector().unwrap();

            let mut mps = MpsBackend::new(seed, 128);
            mps.init(circuit.num_qubits, 0).unwrap();
            mps.apply_instructions(&circuit.instructions).unwrap();
            let mps_amps = mps.export_statevector().unwrap();

            let err = state_l2_diff(&sv_amps, &mps_amps);
            assert!(err < 1e-12, "seed {seed:#x} L2 diff {err:.3e}");
            assert!(mps.truncation_discarded() <= 1e-24);
        }
    }

    #[test]
    fn u1_ill_conditioned_small_dt_parity() {
        let circuit = build_xxz_circuit(12, 8, 1e-4, 0xDEAD_BEEF, true);

        let mut sv = StatevectorBackend::new(42);
        sv.init(circuit.num_qubits, 0).unwrap();
        sv.apply_instructions(&circuit.instructions).unwrap();
        let sv_amps = sv.export_statevector().unwrap();

        let mut mps = MpsBackend::new(42, 128);
        mps.init(circuit.num_qubits, 0).unwrap();
        mps.apply_instructions(&circuit.instructions).unwrap();
        let mps_amps = mps.export_statevector().unwrap();

        let err = state_l2_diff(&sv_amps, &mps_amps);
        assert!(err < 1e-12, "ill-conditioned dt=1e-4 L2 diff {err:.3e}");
    }

    #[test]
    fn u1_edge_charge_sectors_vacuum_filled_and_single_excitation() {
        let n = 8;
        // Vacuum N = 0
        let vac = build_xxz_circuit(n, 6, 0.3, 42, false);
        // Fully filled N = n
        let mut filled = Circuit::new(n, 0);
        for q in 0..n {
            filled.add_gate(Gate::Y, &[q]);
        }
        for instr in &vac.instructions {
            filled.instructions.push(instr.clone());
        }
        // Single excitation hopping across the full chain (creates new bond sectors)
        let mut single = Circuit::new(n, 0);
        single.add_gate(Gate::X, &[0]);
        for _ in 0..6 {
            for q in 0..n - 1 {
                single.add_gate(
                    Gate::Fused2q(Box::new(xxz_gate(0.35, 1.0, 0.2))),
                    &[q, q + 1],
                );
            }
        }

        for (label, circuit) in [("vacuum", vac), ("filled", filled), ("single", single)] {
            let mut sv = StatevectorBackend::new(42);
            sv.init(n, 0).unwrap();
            sv.apply_instructions(&circuit.instructions).unwrap();

            let mut mps = MpsBackend::new(42, 64);
            mps.init(n, 0).unwrap();
            mps.apply_instructions(&circuit.instructions).unwrap();

            let err = state_l2_diff(
                &sv.export_statevector().unwrap(),
                &mps.export_statevector().unwrap(),
            );
            assert!(err < 1e-12, "{label} L2 diff {err:.3e}");
        }
    }

    #[test]
    fn u1_non_adjacent_swap_routed_and_asymmetric_gates_parity() {
        let n = 8;
        let mut c = Circuit::new(n, 0);
        c.add_gate(Gate::X, &[0]);
        c.add_gate(Gate::X, &[3]);
        c.add_gate(Gate::X, &[6]);
        // Non-adjacent XXZ with reversed qubit order (q0 > q1)
        let mat = xxz_gate(0.4, 0.9, 0.3);
        c.add_gate(Gate::Fused2q(Box::new(mat)), &[6, 1]);
        c.add_gate(Gate::Fused2q(Box::new(mat)), &[0, 5]);
        // Asymmetric diagonal Cu with q0 > q1
        let cu = [
            [Complex64::from_polar(1.0, 0.2), ZERO],
            [ZERO, Complex64::from_polar(1.0, -0.7)],
        ];
        c.add_gate(Gate::Cu(Box::new(cu)), &[5, 2]);
        c.add_gate(Gate::Swap, &[7, 0]);
        c.add_gate(Gate::Rzz(0.6), &[1, 4]);
        c.add_gate(Gate::Cz, &[2, 6]);

        let mut sv = StatevectorBackend::new(42);
        sv.init(n, 0).unwrap();
        sv.apply_instructions(&c.instructions).unwrap();

        let mut mps = MpsBackend::new(42, 128);
        mps.init(n, 0).unwrap();
        mps.apply_instructions(&c.instructions).unwrap();

        let err = state_l2_diff(
            &sv.export_statevector().unwrap(),
            &mps.export_statevector().unwrap(),
        );
        assert!(err < 1e-12, "non-adjacent routed L2 diff {err:.3e}");
    }

    #[test]
    fn u1_fused_simulate_detects_state_prep_absorbed_into_layer0() {
        // n = 12 triggers 2q fusion in sim::simulate, folding initial X gates into Fused2q/Multi2q.
        let circuit = build_xxz_circuit(12, 4, 0.25, 42, true);
        let fused = crate::circuit::fusion::fuse_circuit(&circuit, true);
        assert_eq!(
            detect_symmetry_summary(fused.num_qubits, &fused.instructions),
            Some(SymmetrySummary::U1Single {
                consumed: fused.instructions.len(),
            })
        );

        let sv_res = sim::simulate(&circuit)
            .backend(BackendKind::Statevector)
            .seed(42)
            .run()
            .unwrap();
        let mps_res = sim::simulate(&circuit)
            .backend(BackendKind::Mps { max_bond_dim: 128 })
            .seed(42)
            .run()
            .unwrap();

        let sv_probs = sv_res.probabilities.unwrap();
        let mps_probs = mps_res.probabilities.unwrap();
        let max_diff = sv_probs
            .iter()
            .zip(mps_probs.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_diff < 1e-12,
            "fused simulate max prob diff {max_diff:.3e}"
        );
    }

    #[test]
    fn u1_fallback_to_dense_on_symmetry_breaking_gate_and_full_readouts() {
        let n = 10;
        let mut c = build_xxz_circuit(n, 4, 0.25, 42, true);
        let prefix_len = c.instructions.len();
        // Symmetry-breaking suffix: H, Rx, Cx, and extra conserving gates after.
        c.add_gate(Gate::H, &[2]);
        c.add_gate(Gate::Rx(0.5), &[5]);
        c.add_gate(Gate::Cx, &[2, 3]);
        c.add_gate(Gate::Ry(-0.3), &[7]);

        assert_eq!(
            detect_symmetry_summary(n, &c.instructions),
            Some(SymmetrySummary::U1Single {
                consumed: prefix_len,
            })
        );

        let mut sv = StatevectorBackend::new(42);
        sv.init(n, 0).unwrap();
        sv.apply_instructions(&c.instructions).unwrap();

        let mut mps = MpsBackend::new(42, 128);
        mps.init(n, 0).unwrap();
        mps.apply_instructions(&c.instructions).unwrap();

        let err = state_l2_diff(
            &sv.export_statevector().unwrap(),
            &mps.export_statevector().unwrap(),
        );
        assert!(err < 1e-12, "fallback suffix L2 diff {err:.3e}");

        // Check probabilities, expectations, and entanglement entropy parity.
        let sv_p = sv.probabilities().unwrap();
        let mps_p = mps.probabilities().unwrap();
        let max_p = sv_p
            .iter()
            .zip(mps_p.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(max_p < 1e-12);

        let obs = vec![
            vec![PauliTerm::z(0)],
            vec![PauliTerm::z(n / 2)],
            vec![PauliTerm::x(2), PauliTerm::z(3)],
        ];
        let sv_e = sv.pauli_expectations(&obs).unwrap();
        let mps_e = mps.pauli_expectations(&obs).unwrap();
        for (a, b) in sv_e.iter().zip(&mps_e) {
            assert!((a - b).abs() < 1e-12);
        }
        let sub: Vec<usize> = (0..n / 2).collect();
        assert!(mps.entanglement_entropy(&sub).unwrap() >= 0.0);
    }

    #[test]
    fn u1_certified_fubini_study_bound_holds_under_truncation() {
        let n = 10;
        let circuit = build_xxz_circuit(n, 10, 0.45, 42, true);

        let mut sv = StatevectorBackend::new(42);
        sv.init(n, 0).unwrap();
        sv.apply_instructions(&circuit.instructions).unwrap();
        let exact = sv.export_statevector().unwrap();

        for &cap in &[2usize, 4, 8, 16] {
            let mut mps = MpsBackend::new(42, cap);
            mps.init(n, 0).unwrap();
            mps.apply_instructions(&circuit.instructions).unwrap();
            let approx = mps.export_statevector().unwrap();

            let overlap: Complex64 = exact.iter().zip(&approx).map(|(a, b)| a.conj() * b).sum();
            let true_fidelity = overlap.norm_sqr();
            let lower = mps.fidelity_lower_bound();
            assert!(
                lower <= true_fidelity + 1e-12,
                "cap={cap}: certified lower bound {lower:.8} exceeded true fidelity {true_fidelity:.8}"
            );

            let phase = if overlap.norm() > 0.0 {
                overlap / overlap.norm()
            } else {
                ONE
            };
            let true_2norm: f64 = exact
                .iter()
                .zip(&approx)
                .map(|(a, b)| (*a - *b * phase.conj()).norm_sqr())
                .sum::<f64>()
                .sqrt();
            let upper = mps.truncation_2norm_bound();
            assert!(
                true_2norm <= upper + 1e-12,
                "cap={cap}: true 2-norm err {true_2norm:.8} exceeded bound {upper:.8}"
            );
        }
    }

    #[test]
    fn u1_coupling_invariant_holds_across_truncated_and_untruncated_layers() {
        let n = 8;
        let bits = vec![0, 1, 0, 1, 0, 1, 0, 1];
        let mut mps = U1Mps::from_basis_bits(&bits);
        let mut ws: Vec<U1WorkerScratch> = (0..2).map(|_| U1WorkerScratch::default()).collect();
        let limits = ResolvedLimits::process_default();
        let cap = limits.mps_workspace_elements();

        for step in 0..12 {
            let start = step % 2;
            let mat = xxz_gate(0.35, 0.9, 0.5);
            let gate = U1Gate2q {
                g00: mat[0][0],
                g11: mat[3][3],
                g_mid: [[mat[1][1], mat[1][2]], [mat[2][1], mat[2][2]]],
                is_diagonal: false,
            };
            let gates = (start..n - 1).step_by(2).map(|k| (k, gate)).collect();
            let report = mps
                .apply_layer(&U1Layer { gates }, 6, 1e-12, cap, &limits, &mut ws)
                .unwrap();
            if step == 6 || report.min_bond_norm < 1e-4 {
                mps.recanonicalize_exact(&mut ws).unwrap();
            }

            // Check Lambda[k] * B[k] == A[k] * Lambda[k + 1] at every site and sector.
            for k in 0..n {
                for a_blk in &mps.left[k].blocks {
                    let b_blk = mps.right[k]
                        .get(a_blk.q_left, a_blk.phys)
                        .expect("matching right block");
                    let lam_l = mps.lambda[k].get(a_blk.q_left).unwrap();
                    let lam_r = mps.lambda[k + 1].get(a_blk.q_right()).unwrap();
                    let mut max_err = 0.0f64;
                    for (r, &ll) in lam_l.iter().enumerate().take(a_blk.rows) {
                        for (c, &lr) in lam_r.iter().enumerate().take(a_blk.cols) {
                            let lhs = b_blk.data[r * a_blk.cols + c] * ll;
                            let rhs = a_blk.data[r * a_blk.cols + c] * lr;
                            max_err = max_err.max((lhs - rhs).norm());
                        }
                    }
                    assert!(
                        max_err < 1e-12,
                        "step {step} site {k} coupling err {max_err:.3e}"
                    );
                }
            }
        }
    }

    #[test]
    fn u1_16q_untruncated_xxz_parity_both_seeds() {
        for &seed in &[42u64, 0xDEAD_BEEF] {
            let circuit = build_xxz_circuit(16, 4, 0.25, seed, true);
            assert!(matches!(
                detect_symmetry_summary(circuit.num_qubits, &circuit.instructions),
                Some(SymmetrySummary::U1Single { .. })
            ));

            let mut sv = StatevectorBackend::new(seed);
            sv.init(circuit.num_qubits, 0).unwrap();
            sv.apply_instructions(&circuit.instructions).unwrap();
            let sv_amps = sv.export_statevector().unwrap();

            let mut mps = MpsBackend::new(seed, 256);
            mps.init(circuit.num_qubits, 0).unwrap();
            mps.apply_instructions(&circuit.instructions).unwrap();
            let mps_amps = mps.export_statevector().unwrap();

            let err = state_l2_diff(&sv_amps, &mps_amps);
            assert!(err < 1e-12, "16q seed {seed:#x} L2 diff {err:.3e}");
        }
    }

    #[test]
    fn u1_full_readout_parity_counts_rdm_overlap_and_exact_mode() {
        let n = 8;
        let circuit = build_xxz_circuit(n, 6, 0.3, 42, true);

        let mut sv = StatevectorBackend::new(42);
        sv.init(n, 0).unwrap();
        sv.apply_instructions(&circuit.instructions).unwrap();

        let mut mps = MpsBackend::new_exact(42);
        mps.init(n, 0).unwrap();
        mps.apply_instructions(&circuit.instructions).unwrap();

        assert_eq!(mps.truncation_discarded(), 0.0);
        assert_eq!(mps.fidelity_lower_bound(), 1.0);

        // Self-overlap is 1.0, and overlap with another U(1) state matches SV.
        assert!((mps.overlap_sq(&mps).unwrap() - 1.0).abs() < 1e-12);
        let mut other_mps = MpsBackend::new(42, 64);
        let other_circ = build_xxz_circuit(n, 4, 0.2, 0xDEAD_BEEF, true);
        other_mps.init(n, 0).unwrap();
        other_mps
            .apply_instructions(&other_circ.instructions)
            .unwrap();
        let mut other_sv = StatevectorBackend::new(42);
        other_sv.init(n, 0).unwrap();
        other_sv
            .apply_instructions(&other_circ.instructions)
            .unwrap();

        let ov_sv = sv.overlap_sq(&other_sv).unwrap();
        let ov_mps = mps.overlap_sq(&other_mps).unwrap();
        assert!(
            (ov_sv - ov_mps).abs() < 1e-12,
            "overlap_sq diff: sv={ov_sv} mps={ov_mps}"
        );

        // Reduced density matrix parity on a 2-qubit subsystem.
        let rdm_sv = sv.reduced_density_matrix(&[2, 5]).unwrap();
        let rdm_mps = mps.reduced_density_matrix(&[2, 5]).unwrap();
        let rdm_err = state_l2_diff(&rdm_sv, &rdm_mps);
        assert!(rdm_err < 1e-12, "RDM L2 diff {rdm_err:.3e}");

        // Sample counts distribution parity over 4096 shots via sim::simulate.
        let shots = 4096usize;
        let probs = sv.probabilities().unwrap();
        let mut measured = circuit.clone();
        measured.num_classical_bits = n;
        for q in 0..n {
            measured.add_measure(q, q);
        }
        let counts_res = sim::simulate(&measured)
            .backend(BackendKind::Mps { max_bond_dim: 128 })
            .seed(42)
            .sample_counts(shots)
            .unwrap();
        let total: u64 = counts_res.counts.values().sum();
        assert_eq!(total, shots as u64);
        let mut max_prob_err = 0.0f64;
        for (idx, p) in probs.iter().enumerate() {
            let emp = counts_res
                .counts
                .get(&[idx as u64][..])
                .copied()
                .unwrap_or(0) as f64
                / shots as f64;
            max_prob_err = max_prob_err.max((emp - p).abs());
        }
        assert!(
            max_prob_err < 0.03,
            "sample_counts max err {max_prob_err:.4}"
        );
    }

    #[test]
    fn u1_min_fidelity_abort_and_mid_circuit_measure_fallback() {
        // min_fidelity_estimate abort on tight bond cap.
        let circuit = build_xxz_circuit(10, 10, 0.45, 42, true);
        let mut limits = ResolvedLimits::process_default();
        limits.min_fidelity_estimate = Some(0.9999);
        let mut mps = MpsBackend::with_limits(42, 2, &limits);
        mps.init(10, 0).unwrap();
        let err = mps
            .apply_instructions(&circuit.instructions)
            .expect_err("tight min_fidelity_estimate must abort U(1) evolution");
        assert!(
            matches!(
                err,
                crate::error::PrismError::IncompatibleBackend { ref backend, .. } if backend == "Mps"
            ),
            "unexpected error: {err:?}"
        );

        // Mid-circuit Measure + Reset fallback after U(1) prefix preserves exact probabilities.
        let n = 6;
        let mut meas_circ = build_xxz_circuit(n, 4, 0.25, 42, true);
        meas_circ.num_classical_bits = 2;
        meas_circ.add_measure(2, 0);
        meas_circ.add_reset(2);
        meas_circ.add_gate(Gate::H, &[2]);
        meas_circ.add_measure(3, 1);

        let mut mps_m = MpsBackend::new(42, 64);
        mps_m.init(n, 2).unwrap();
        mps_m.apply_instructions(&meas_circ.instructions).unwrap();
        let norm: f64 = mps_m.probabilities().unwrap().iter().sum();
        assert!((norm - 1.0).abs() < 1e-12);
    }

    #[test]
    fn u1_batched_gates_and_clone_fresh_zero_contract() {
        let n = 6;
        let mut c = Circuit::new(n, 0);
        c.add_gate(
            Gate::MultiFused(Box::new(crate::gates::MultiFusedData {
                gates: vec![
                    (0, Gate::X.matrix_2x2()),
                    (2, Gate::Y.matrix_2x2()),
                    (4, Gate::Rx(std::f64::consts::PI).matrix_2x2()),
                ],
                all_diagonal: false,
            })),
            &[0, 2, 4],
        );
        c.add_gate(
            Gate::BatchPhase(Box::new(crate::gates::BatchPhaseData {
                phases: vec![
                    (2, Complex64::from_polar(1.0, 0.4)),
                    (5, Complex64::from_polar(1.0, -0.9)),
                ]
                .into(),
            })),
            &[0, 2, 5],
        );
        c.add_gate(
            Gate::BatchRzz(Box::new(crate::gates::BatchRzzData {
                edges: vec![(0, 1, 0.3), (2, 3, -0.5), (4, 5, 0.7)],
            })),
            &[0, 1, 2, 3, 4, 5],
        );
        c.add_gate(Gate::Fused2q(Box::new(xxz_gate(0.3, 1.0, 0.4))), &[1, 2]);
        c.add_gate(Gate::Fused2q(Box::new(xxz_gate(0.3, 0.8, 0.2))), &[3, 4]);

        assert!(matches!(
            detect_symmetry_summary(n, &c.instructions),
            Some(SymmetrySummary::U1Single { .. } | SymmetrySummary::U1Multi { .. })
        ));

        let mut sv = StatevectorBackend::new(42);
        sv.init(n, 0).unwrap();
        sv.apply_instructions(&c.instructions).unwrap();

        let mut base = MpsBackend::new(42, 64);
        base.init(n, 0).unwrap();
        let mut cloned = base.clone();
        assert!(cloned.fresh_zero);
        cloned.apply_instructions(&c.instructions).unwrap();
        assert!(!cloned.fresh_zero);

        let err = state_l2_diff(
            &sv.export_statevector().unwrap(),
            &cloned.export_statevector().unwrap(),
        );
        assert!(err < 1e-12, "batched U(1) gates L2 diff {err:.3e}");
    }

    #[test]
    fn u1_adversarial_edge_cases_and_bounds() {
        // 1. Degenerate states: before init() and width < 4.
        let mut uninit = MpsBackend::new(42, 16);
        uninit.apply_instructions(&[]).unwrap();
        let small = build_xxz_circuit(3, 4, 0.3, 42, true);
        assert!(detect_symmetry_summary(3, &small.instructions).is_none());
        let mut mps_small = MpsBackend::new(42, 16);
        mps_small.init(3, 0).unwrap();
        mps_small.apply_instructions(&small.instructions).unwrap();

        // 2. Non-finite parameters are rejected cleanly by detect_symmetry_summary.
        for (gate, targets) in [
            (Gate::Rz(f64::NAN), &[0][..]),
            (Gate::P(f64::INFINITY), &[0]),
            (Gate::Rzz(f64::NAN), &[0, 1]),
            (Gate::Rx(f64::NAN), &[0]),
        ] {
            let mut c = Circuit::new(4, 0);
            c.instructions.push(crate::Instruction::Gate {
                gate,
                targets: targets.into(),
            });
            c.add_gate(Gate::Cz, &[0, 1]);
            c.add_gate(Gate::Cz, &[2, 3]);
            assert!(detect_symmetry_summary(4, &c.instructions).is_none());
        }

        // 3. DiagonalBatch with 1q + 2q entries matches StatevectorBackend.
        let mut db_circ = Circuit::new(6, 0);
        for q in (1..6).step_by(2) {
            db_circ.add_gate(Gate::X, &[q]);
        }
        db_circ.add_gate(
            Gate::DiagonalBatch(Box::new(crate::gates::DiagonalBatchData {
                entries: vec![
                    crate::gates::DiagEntry::Phase1q {
                        qubit: 0,
                        d0: ONE,
                        d1: Complex64::from_polar(1.0, 0.4),
                    },
                    crate::gates::DiagEntry::Phase2q {
                        q0: 0,
                        q1: 1,
                        phase: Complex64::from_polar(1.0, -0.6),
                    },
                    crate::gates::DiagEntry::Parity2q {
                        q0: 2,
                        q1: 3,
                        same: Complex64::from_polar(1.0, -0.25),
                        diff: Complex64::from_polar(1.0, 0.25),
                    },
                ],
            })),
            &[0, 1, 2, 3],
        );
        db_circ.add_gate(Gate::Fused2q(Box::new(xxz_gate(0.3, 0.8, 0.3))), &[1, 2]);
        db_circ.add_gate(Gate::Fused2q(Box::new(xxz_gate(0.3, 0.8, 0.3))), &[3, 4]);
        assert!(matches!(
            detect_symmetry_summary(6, &db_circ.instructions),
            Some(SymmetrySummary::U1Single { .. } | SymmetrySummary::U1Multi { .. })
        ));
        let mut sv = StatevectorBackend::new(42);
        sv.init(6, 0).unwrap();
        sv.apply_instructions(&db_circ.instructions).unwrap();
        let mut mps = MpsBackend::new(42, 64);
        mps.init(6, 0).unwrap();
        mps.apply_instructions(&db_circ.instructions).unwrap();
        assert!(
            state_l2_diff(
                &sv.export_statevector().unwrap(),
                &mps.export_statevector().unwrap()
            ) < 1e-12
        );

        // 4. Phase before absorbed X flip + pending_diag absorbed during virtual SWAP routing.
        let mut phase_swap = Circuit::new(6, 0);
        phase_swap.add_gate(Gate::Rz(0.7), &[0]);
        phase_swap.add_gate(Gate::P(0.4), &[1]);
        // Fused U_xxz * (X x I) on untouched (0, 1) after diagonal 1q phase on qubit 0.
        let raw = xxz_gate(0.3, 0.9, 0.4);
        let mut fused_x0 = [[ZERO; 4]; 4];
        for r in 0..4 {
            for col in 0..4 {
                fused_x0[r][col] = raw[r][col ^ 2];
            }
        }
        phase_swap.add_gate(Gate::Fused2q(Box::new(fused_x0)), &[0, 1]);
        for q in 0..6 {
            phase_swap.add_gate(Gate::Rz(0.2 + 0.1 * q as f64), &[q]);
        }
        phase_swap.add_gate(Gate::Fused2q(Box::new(raw)), &[0, 4]);
        assert!(matches!(
            detect_symmetry_summary(6, &phase_swap.instructions),
            Some(SymmetrySummary::U1Single { .. } | SymmetrySummary::U1Multi { .. })
        ));
        let mut sv2 = StatevectorBackend::new(42);
        sv2.init(6, 0).unwrap();
        sv2.apply_instructions(&phase_swap.instructions).unwrap();
        let mut mps2 = MpsBackend::new(42, 64);
        mps2.init(6, 0).unwrap();
        mps2.apply_instructions(&phase_swap.instructions).unwrap();
        assert!(
            state_l2_diff(
                &sv2.export_statevector().unwrap(),
                &mps2.export_statevector().unwrap()
            ) < 1e-12
        );

        // 5. Partial rollback on Multi2q where entry 1 breaks U(1): prefix stops before Multi2q.
        let mut partial = build_xxz_circuit(6, 2, 0.25, 42, true);
        let prefix_len = partial.instructions.len();
        partial.add_gate(
            Gate::Multi2q(Box::new(crate::gates::Multi2qData {
                gates: vec![
                    (0, 1, xxz_gate(0.2, 0.5, 0.5)),
                    (2, 3, Gate::Cx.matrix_4x4()),
                ],
            })),
            &[0, 1, 2, 3],
        );
        assert_eq!(
            detect_symmetry_summary(6, &partial.instructions),
            Some(SymmetrySummary::U1Single {
                consumed: prefix_len,
            })
        );
        let mut sv3 = StatevectorBackend::new(42);
        sv3.init(6, 0).unwrap();
        sv3.apply_instructions(&partial.instructions).unwrap();
        let mut mps3 = MpsBackend::new(42, 64);
        mps3.init(6, 0).unwrap();
        mps3.apply_instructions(&partial.instructions).unwrap();
        assert!(
            state_l2_diff(
                &sv3.export_statevector().unwrap(),
                &mps3.export_statevector().unwrap()
            ) < 1e-12
        );

        // 6. Certified Fubini-Study bound across deeply truncated U(1) + dense fallback,
        //    exercising automatic RECANON_NORM_FLOOR recanonicalization and checking no
        //    zero-bond SiteTensor panics even under aggressive truncation.
        let mut deep = build_xxz_circuit(8, 36, 0.45, 42, true);
        deep.add_gate(Gate::H, &[2]);
        deep.add_gate(Gate::Cx, &[2, 3]);
        deep.add_gate(Gate::H, &[5]);
        deep.add_gate(Gate::Cx, &[5, 6]);
        let mut sv4 = StatevectorBackend::new(42);
        sv4.init(8, 0).unwrap();
        sv4.apply_instructions(&deep.instructions).unwrap();
        let exact = sv4.export_statevector().unwrap();

        let mut mps4 = MpsBackend::new(42, 2);
        mps4.init(8, 0).unwrap();
        match mps4.apply_instructions(&deep.instructions) {
            Ok(()) => {
                let approx = mps4.export_statevector().unwrap();
                let ov: Complex64 = exact.iter().zip(&approx).map(|(a, b)| a.conj() * b).sum();
                assert!(mps4.fidelity_lower_bound() <= ov.norm_sqr() + 1e-12);
            }
            Err(crate::error::PrismError::InvalidParameter { .. }) => {
                // Aggressive cap=2 truncation cleanly reported vanished weight instead of panicking.
            }
            Err(other) => panic!("unexpected error under cap=2 truncation: {other:?}"),
        }

        // 7. Workspace cap rejection returns ResourceLimit cleanly.
        let mut tiny_limits = ResolvedLimits::process_default();
        tiny_limits.mps_workspace_qubits.value = 2;
        let big_u1 = build_xxz_circuit(8, 6, 0.35, 42, true);
        let mut mps_cap = MpsBackend::with_limits(42, 64, &tiny_limits);
        mps_cap.init(8, 0).unwrap();
        let res = mps_cap.apply_instructions(&big_u1.instructions);
        assert!(matches!(
            res,
            Err(crate::error::PrismError::ResourceLimit(_))
        ));
    }

    fn right_mul_x(mat: &[[Complex64; 4]; 4], flip0: bool, flip1: bool) -> [[Complex64; 4]; 4] {
        let mask = (usize::from(flip0) << 1) | usize::from(flip1);
        let mut out = [[ZERO; 4]; 4];
        for r in 0..4 {
            for c in 0..4 {
                out[r][c] = mat[r][c ^ mask];
            }
        }
        out
    }

    fn right_mul_h(mat: &[[Complex64; 4]; 4], h0: bool, h1: bool) -> [[Complex64; 4]; 4] {
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let mut cur = *mat;
        if h0 {
            let mut next = [[ZERO; 4]; 4];
            for r in 0..4 {
                next[r][0] = (cur[r][0] + cur[r][2]) * s;
                next[r][2] = (cur[r][0] - cur[r][2]) * s;
                next[r][1] = (cur[r][1] + cur[r][3]) * s;
                next[r][3] = (cur[r][1] - cur[r][3]) * s;
            }
            cur = next;
        }
        if h1 {
            let mut next = [[ZERO; 4]; 4];
            for r in 0..4 {
                next[r][0] = (cur[r][0] + cur[r][1]) * s;
                next[r][1] = (cur[r][0] - cur[r][1]) * s;
                next[r][2] = (cur[r][2] + cur[r][3]) * s;
                next[r][3] = (cur[r][2] - cur[r][3]) * s;
            }
            cur = next;
        }
        cur
    }

    fn assert_mps_matches_sv(circuit: &Circuit, label: &str) {
        let mut sv = StatevectorBackend::new(42);
        sv.init(circuit.num_qubits, 0).unwrap();
        sv.apply_instructions(&circuit.instructions).unwrap();

        let mut mps = MpsBackend::new(42, 64);
        mps.init(circuit.num_qubits, 0).unwrap();
        mps.apply_instructions(&circuit.instructions).unwrap();

        let err = state_l2_diff(
            &sv.export_statevector().unwrap(),
            &mps.export_statevector().unwrap(),
        );
        assert!(err < 1e-12, "{label}: L2 diff {err:.3e}");
    }

    #[test]
    fn u1_planner_no_silent_drop_overlapping_and_disjoint_pending_flips() {
        let raw_xxz = xxz_gate(0.35, 0.9, 0.4);
        let xxz_ix = right_mul_x(&raw_xxz, false, true);
        let xxz_xi = right_mul_x(&raw_xxz, true, false);

        // Overlapping trigger: flushing Cz(0, 3) routes across site 2 and marks it touched
        // before Fused2q(U_xxz * (I x X))(0, 2) can claim an initial flip on qubit 2.
        let mut overlap = Circuit::new(4, 0);
        overlap.add_gate(Gate::Cz, &[0, 3]);
        overlap.add_gate(Gate::Fused2q(Box::new(xxz_ix)), &[0, 2]);
        overlap.add_gate(Gate::Z, &[0]);
        assert!(matches!(
            detect_symmetry_summary(4, &overlap.instructions),
            Some(SymmetrySummary::U1Single { consumed: 1 })
                | Some(SymmetrySummary::U1Multi { consumed: 1, .. })
                | None
        ));
        assert_mps_matches_sv(&overlap, "u1_overlap_pending_flip");

        // Disjoint trigger: pending Fused2q(U_xxz * (X x I))(1, 2) must not be dropped when
        // Cz(0, 1) flushes Cz(0, 3) first and virtual-SWAPs across sites 1 and 2.
        let mut disjoint = Circuit::new(4, 0);
        disjoint.add_gate(Gate::Cz, &[0, 3]);
        disjoint.add_gate(Gate::Fused2q(Box::new(xxz_xi)), &[1, 2]);
        disjoint.add_gate(Gate::Cz, &[0, 1]);
        assert!(matches!(
            detect_symmetry_summary(4, &disjoint.instructions),
            Some(SymmetrySummary::U1Single { consumed: 3 })
                | Some(SymmetrySummary::U1Multi { consumed: 3, .. })
        ));
        assert_mps_matches_sv(&disjoint, "u1_disjoint_pending_flip");

        // Merge-after-push flip on a disjoint pending pair before routing crosses its sites.
        let mut merged_disjoint = Circuit::new(4, 0);
        merged_disjoint.add_gate(Gate::Cz, &[0, 3]);
        merged_disjoint.add_gate(Gate::Cz, &[1, 2]);
        merged_disjoint.add_gate(Gate::Fused2q(Box::new(xxz_xi)), &[1, 2]);
        merged_disjoint.add_gate(Gate::Cz, &[0, 1]);
        assert_mps_matches_sv(&merged_disjoint, "u1_merged_disjoint_pending_flip");
    }

    #[test]
    fn z2_planner_no_silent_drop_z_frame_and_h_frame_pending_flips() {
        let rxx = pauli_rot_2q_matrix(0.65, PauliAxis::X, PauliAxis::X);
        let cz = Gate::Cz.matrix_4x4();
        // `Rxx * Cz` is Z-frame Z2-conserving, neither U(1)-conserving nor H-frame Z2-conserving.
        let rxx_cz = crate::gates::mat_mul_4x4(&rxx, &cz);
        let rxx_ix = right_mul_x(&rxx, false, true);
        let rxx_xi = right_mul_x(&rxx, true, false);
        let rxx_ih = right_mul_h(&rxx, false, true);
        let rxx_hi = right_mul_h(&rxx, true, false);

        // Z2 Z-frame overlapping trigger.
        let mut z2_z_overlap = Circuit::new(4, 0);
        z2_z_overlap.add_gate(Gate::Fused2q(Box::new(rxx_cz)), &[0, 3]);
        z2_z_overlap.add_gate(Gate::Fused2q(Box::new(rxx_ix)), &[0, 2]);
        z2_z_overlap.add_gate(Gate::Z, &[0]);
        assert!(matches!(
            detect_symmetry_summary(4, &z2_z_overlap.instructions),
            Some(SymmetrySummary::Z2 {
                consumed: 1,
                h_frame: false,
                ..
            }) | None
        ));
        assert_mps_matches_sv(&z2_z_overlap, "z2_z_overlap_pending_flip");

        // Z2 Z-frame disjoint trigger.
        let mut z2_z_disjoint = Circuit::new(4, 0);
        z2_z_disjoint.add_gate(Gate::Fused2q(Box::new(rxx_cz)), &[0, 3]);
        z2_z_disjoint.add_gate(Gate::Fused2q(Box::new(rxx_xi)), &[1, 2]);
        z2_z_disjoint.add_gate(Gate::Fused2q(Box::new(rxx_cz)), &[0, 1]);
        assert!(matches!(
            detect_symmetry_summary(4, &z2_z_disjoint.instructions),
            Some(SymmetrySummary::Z2 {
                consumed: 3,
                h_frame: false,
                ..
            })
        ));
        assert_mps_matches_sv(&z2_z_disjoint, "z2_z_disjoint_pending_flip");

        // Z2 H-frame overlapping trigger (with leading H to force H-frame, and without).
        let mut z2_h_overlap = Circuit::new(4, 0);
        z2_h_overlap.add_gate(Gate::H, &[0]);
        z2_h_overlap.add_gate(Gate::Rzz(0.45), &[0, 3]);
        z2_h_overlap.add_gate(Gate::Fused2q(Box::new(rxx_ih)), &[0, 2]);
        z2_h_overlap.add_gate(Gate::X, &[0]);
        assert!(matches!(
            detect_symmetry_summary(4, &z2_h_overlap.instructions),
            Some(SymmetrySummary::Z2 {
                consumed: 2,
                h_frame: true,
                ..
            }) | None
        ));
        assert_mps_matches_sv(&z2_h_overlap, "z2_h_overlap_pending_flip");

        let mut z2_h_overlap_bare = Circuit::new(4, 0);
        z2_h_overlap_bare.add_gate(Gate::Rzz(0.45), &[0, 3]);
        z2_h_overlap_bare.add_gate(Gate::Fused2q(Box::new(rxx_ih)), &[0, 2]);
        z2_h_overlap_bare.add_gate(Gate::X, &[0]);
        assert_mps_matches_sv(&z2_h_overlap_bare, "z2_h_overlap_bare_pending_flip");

        // Z2 H-frame disjoint trigger (with leading H and bare).
        let mut z2_h_disjoint = Circuit::new(4, 0);
        z2_h_disjoint.add_gate(Gate::H, &[0]);
        z2_h_disjoint.add_gate(Gate::Rzz(0.45), &[0, 3]);
        z2_h_disjoint.add_gate(Gate::Fused2q(Box::new(rxx_hi)), &[1, 2]);
        z2_h_disjoint.add_gate(Gate::Rzz(0.35), &[0, 1]);
        assert!(matches!(
            detect_symmetry_summary(4, &z2_h_disjoint.instructions),
            Some(SymmetrySummary::Z2 {
                consumed: 4,
                h_frame: true,
                ..
            })
        ));
        assert_mps_matches_sv(&z2_h_disjoint, "z2_h_disjoint_pending_flip");

        let mut z2_h_disjoint_bare = Circuit::new(4, 0);
        z2_h_disjoint_bare.add_gate(Gate::Rzz(0.45), &[0, 3]);
        z2_h_disjoint_bare.add_gate(Gate::Fused2q(Box::new(rxx_hi)), &[1, 2]);
        z2_h_disjoint_bare.add_gate(Gate::Rzz(0.35), &[0, 1]);
        assert!(matches!(
            detect_symmetry_summary(4, &z2_h_disjoint_bare.instructions),
            Some(SymmetrySummary::Z2 {
                consumed: 3,
                h_frame: true,
                ..
            })
        ));
        assert_mps_matches_sv(&z2_h_disjoint_bare, "z2_h_disjoint_bare_pending_flip");
    }
}
