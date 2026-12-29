//! Entry point of the symmetry-conserving prefix: detection, the run, and the return to
//! the dense path when the block-sparse chain needs a wider bond.

use super::super::{EXACT_DISCARD_BOUND, MpsBackend, SiteTensor};
use super::SymRightChain;
use super::detect::SiteMap;
#[cfg(test)]
use super::detect_multi::MultiLayers;
use super::detect_multi::{SymPlan, detect_sym_prefix};
use crate::circuit::Instruction;
use crate::error::Result;

/// Minimum chain width at which symmetry parallel TEBD runs on the global Rayon pool
/// instead of the narrow pool on performance cores. Below this width a layer has at most
/// 7 bonds, where stragglers on efficiency cores outweigh the extra threads.
#[cfg(feature = "parallel")]
const MIN_GLOBAL_POOL_U1_QUBITS: usize = 16;

/// Dense chain and layout a symmetry-conserving prefix leaves behind.
struct SymRun {
    sites: Vec<SiteTensor>,
    exact_right_canon: bool,
    sym_chain: Option<SymRightChain>,
    logical_to_site: Vec<usize>,
    site_to_logical: Vec<usize>,
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::backend::mps) enum SymmetrySummary {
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
pub(in crate::backend::mps) fn detect_symmetry_summary(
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
    pub(in crate::backend::mps) fn try_apply_u1_prefix(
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
}
