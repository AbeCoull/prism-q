//! Fusion plan capture and replay. [`FusionPlan`] records the block structure fusion chose
//! from the gate sequence, with a recipe per fused payload, so a later binding rebuilds the
//! matrices without re-running fusion unless the new angles break a recorded decision.

mod eval;
mod plan_build;
#[cfg(any(kani, test))]
mod replay_proofs;
mod tracer;
use std::cell::RefCell;

use num_complex::Complex64;

use super::Circuit;
use super::fusion::is_identity;
use super::parameter::{Parameters, angle_of, probe_binding_values};
use crate::gates::{Gate, is_diagonal_2x2, is_diagonal_4x4};

#[cfg(test)]
pub(crate) use eval::write_angle;
use eval::*;
use plan_build::*;
use tracer::*;
pub(crate) use tracer::{FusionPlan, Place, Tracer, WHOLE};

struct ReplayCache {
    mat2: Vec<Option<[[Complex64; 2]; 2]>>,
    mat4: Vec<Option<[[Complex64; 4]; 4]>>,
}

thread_local! {
    static REPLAY_CACHE: RefCell<ReplayCache> = const {
        RefCell::new(ReplayCache {
            mat2: Vec::new(),
            mat4: Vec::new(),
        })
    };
}

impl FusionPlan {
    /// Settle the fused structure of `template` for a `state_qubits`-wide buffer
    /// under `params` and record how to rebuild the angle-derived payloads.
    ///
    /// Returns the fused skeleton, and the plan when every payload in it has a
    /// recipe. When the template's initial angles collapse a parameterized run
    /// to the identity or a named gate, retries once at a deterministic generic
    /// binding so later generic bindings can still replay. A `None` plan means
    /// a binding has to run fusion itself.
    pub(crate) fn capture_with_params(
        template: &Circuit,
        params: &Parameters,
        state_qubits: usize,
        profile: super::fusion::FusionProfile,
        batching: bool,
    ) -> (Circuit, Option<FusionPlan>) {
        let (fused, plan) = Self::capture_once(template, params, state_qubits, profile, batching);
        if plan.is_some() || params.is_empty() {
            return (fused, plan);
        }
        let probe_values = probe_binding_values(params.num_slots());
        if let Ok(probed) = params.bind(template, &probe_values) {
            let (probe_fused, probe_plan) =
                Self::capture_once(&probed, params, state_qubits, profile, batching);
            if probe_plan.is_some() {
                return (probe_fused, probe_plan);
            }
        }
        (fused, None)
    }

    pub(crate) fn capture_once(
        template: &Circuit,
        params: &Parameters,
        state_qubits: usize,
        profile: super::fusion::FusionProfile,
        batching: bool,
    ) -> (Circuit, Option<FusionPlan>) {
        let mut tracer = Tracer::tracking(template, params);
        let fused =
            super::fusion::fuse_at_width(template, state_qubits, profile, batching, &mut tracer)
                .into_owned();
        if tracer.bailed || tracer.input.len() != fused.instructions.len() {
            return (fused, None);
        }

        let mut steps = Vec::new();
        let mut sites = Vec::new();
        for (i, (inst, prov)) in fused.instructions.iter().zip(&tracer.input).enumerate() {
            if !record_sites(
                i as u32,
                inst,
                prov,
                &tracer.constant_sources,
                &mut steps,
                &mut sites,
            ) {
                return (fused, None);
            }
        }
        let plan = build_plan(
            &fused,
            steps,
            sites,
            std::mem::take(&mut tracer.guard_steps),
            std::mem::take(&mut tracer.guards),
        );
        (fused, Some(plan))
    }

    #[cfg(test)]
    pub(crate) fn capture(
        template: &Circuit,
        state_qubits: usize,
        profile: super::fusion::FusionProfile,
    ) -> (Circuit, Option<FusionPlan>) {
        let params = Parameters::all_rotations(template);
        Self::capture_with_params(template, &params, state_qubits, profile, true)
    }

    /// Rebuild every payload of `skeleton` from `bound`.
    ///
    /// Returns false when a bound angle invalidates a decision the plan rests
    /// on: a fused block collapsing to the identity, becoming a named gate, or
    /// changing whether it is diagonal. Fusion would have emitted a different
    /// stream in each case, so the caller re-runs it.
    #[must_use]
    pub(crate) fn replay(&self, bound: &Circuit, skeleton: &mut Circuit) -> bool {
        if self.shared_2x2_count == 0 && self.shared_4x4_count == 0 {
            return self.replay_with_cache(bound, skeleton, None, None);
        }
        let n2 = self.shared_2x2_count as usize;
        let n4 = self.shared_4x4_count as usize;
        REPLAY_CACHE.with(|cell| {
            let mut cache = cell.borrow_mut();
            if cache.mat2.len() < n2 {
                cache.mat2.resize(n2, None);
            }
            cache.mat2[..n2].fill(None);
            if cache.mat4.len() < n4 {
                cache.mat4.resize(n4, None);
            }
            cache.mat4[..n4].fill(None);
            let ReplayCache { mat2, mat4 } = &mut *cache;
            self.replay_with_cache(
                bound,
                skeleton,
                (n2 > 0).then_some(&mut mat2[..n2]),
                (n4 > 0).then_some(&mut mat4[..n4]),
            )
        })
    }

    fn replay_with_cache(
        &self,
        bound: &Circuit,
        skeleton: &mut Circuit,
        mut mat2: Option<&mut [Option<[[Complex64; 2]; 2]>]>,
        mut mat4: Option<&mut [Option<[[Complex64; 4]; 4]>]>,
    ) -> bool {
        for guard in &self.guards {
            let holds = match guard {
                Guard::Fuses1q(sr, diagonal) => {
                    let mat = cached_product_2x2(
                        &self.guard_steps,
                        bound,
                        sr,
                        mat2.as_deref_mut(),
                        mat4.as_deref_mut(),
                    );
                    !is_identity(&mat)
                        && is_diagonal_2x2(&mat) == *diagonal
                        && (!could_be_named(&mat) || Gate::recognize_matrix(&mat).is_none())
                }
                Guard::Diag1q(sr, diagonal) => {
                    let mat = cached_product_2x2(
                        &self.guard_steps,
                        bound,
                        sr,
                        mat2.as_deref_mut(),
                        mat4.as_deref_mut(),
                    );
                    is_diagonal_2x2(&mat) == *diagonal
                }
                Guard::Diag4q(sr, diagonal) => {
                    let mat = cached_product_4x4(
                        &self.guard_steps,
                        bound,
                        sr.range.clone(),
                        sr.slot,
                        mat4.as_deref_mut(),
                    );
                    is_diagonal_4x4(&mat) == *diagonal
                }
                Guard::Phase2q(sr) => {
                    let mat = cached_product_4x4(
                        &self.guard_steps,
                        bound,
                        sr.range.clone(),
                        sr.slot,
                        mat4.as_deref_mut(),
                    );
                    is_phase_pair(&mat)
                }
            };
            if !holds {
                return false;
            }
        }
        for site in &self.sites {
            let inst = &mut skeleton.instructions[site.instruction as usize];
            match &site.recipe {
                Recipe::Mat2(sr, diagonal) => {
                    let mat = cached_product_2x2(
                        &self.steps,
                        bound,
                        sr,
                        mat2.as_deref_mut(),
                        mat4.as_deref_mut(),
                    );
                    if !write_2x2(inst, site.entry as usize, mat, *diagonal) {
                        return false;
                    }
                }
                Recipe::Mat4(sr, diagonal) => {
                    let mat = cached_product_4x4(
                        &self.steps,
                        bound,
                        sr.range.clone(),
                        sr.slot,
                        mat4.as_deref_mut(),
                    );
                    if !write_4x4(inst, site.entry as usize, mat, *diagonal) {
                        return false;
                    }
                }
                Recipe::Phase(sr) | Recipe::Parity(sr) => {
                    let mat = cached_product_4x4(
                        &self.steps,
                        bound,
                        sr.range.clone(),
                        sr.slot,
                        mat4.as_deref_mut(),
                    );
                    if !write_diagonal_pair(
                        inst,
                        site.entry as usize,
                        mat,
                        matches!(site.recipe, Recipe::Parity(_)),
                    ) {
                        return false;
                    }
                }
                Recipe::Angle(src) => {
                    let theta = angle_of(&bound.instructions[*src as usize]);
                    if !write_angle(inst, site.entry as usize, theta) {
                        return false;
                    }
                }
            }
        }
        true
    }
}

#[cfg(test)]
mod tests;
