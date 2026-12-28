//! Route and contraction of one causal cone within the limits of the options.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::cone::Cone;
use super::fold::FoldPlan;
use super::grouping::Group;
use super::options::{ChronosOptions, ChronosRoute};
use super::parity::{ParityLimits, ParityPlan, ParityRefusal};
use super::{over_limit, quotient};
use crate::engines::unified_pauli::quotient::CompiledPauliQuotient;
use crate::error::{PrismError, ResourceKind, Result};
use crate::limits::{ResolvedLimits, checked_pow2};

#[derive(Debug)]
pub(super) enum ConePlan {
    Folded(FoldPlan),
    Parity(Box<ParityPlan>),
    Quotient(Box<CompiledPauliQuotient>),
}

/// `2^bits`, saturating.
pub(super) fn pow2(bits: usize) -> u128 {
    checked_pow2(bits).map_or(u128::MAX, |entries| entries as u128)
}

fn refused(refusal: ParityRefusal) -> PrismError {
    let mut operation = "the parity contraction of a causal cone";
    let (resource, required, limit) = match refusal {
        ParityRefusal::ProductBits { required, limit } => {
            (ResourceKind::Elements, pow2(required), pow2(limit))
        }
        ParityRefusal::SearchBytes { required, limit }
        | ParityRefusal::WorkspaceBytes { required, limit } => {
            (ResourceKind::HostBytes, required as u128, limit as u128)
        }
        ParityRefusal::Work { required, limit } => {
            operation = "all joins of the parity contraction of a causal cone";
            (ResourceKind::Elements, required, limit)
        }
    };
    over_limit(operation.into(), resource, required, limit)
}

pub(super) struct Planner<'a> {
    options: &'a ChronosOptions,
    weights: &'a [f64],
    max_bits: u32,
    /// Bytes of the compiled Pauli graphs so far.
    graphs: AtomicUsize,
}

impl<'a> Planner<'a> {
    pub(super) fn new(options: &'a ChronosOptions, weights: &'a [f64]) -> Self {
        let peak = ResolvedLimits::process_default().tn_peak_elements();
        Self {
            options,
            weights,
            max_bits: options.max_message_bits.min(peak.max(1).ilog2()),
            graphs: AtomicUsize::new(0),
        }
    }

    /// Plan every cone. Threads split the memory limit, and a cone that needs more than its
    /// share is planned again alone, so the thread count does not decide what is refused.
    pub(super) fn plan_all(&self, groups: &mut [Group], used: &[bool]) -> Result<()> {
        let missing: Vec<&mut Group> = (groups.iter_mut().zip(used))
            .filter(|(group, used)| **used && group.plan.is_none())
            .map(|(group, _)| group)
            .collect();
        let shares = threads() as usize;
        let fill = |group: &mut Group| -> Result<bool> {
            match self.plan(&group.cone.cone, shares) {
                Ok(plan) => group.plan = Some(Arc::new(plan)),
                Err(refused) if shares > 1 && self.fits_alone(&refused) => return Ok(false),
                Err(refused) => return Err(refused),
            }
            Ok(true)
        };
        #[cfg(feature = "parallel")]
        let planned: Vec<_> = {
            use rayon::prelude::*;
            let planned = missing.into_par_iter().map(|g| (fill(g), g));
            planned.collect()
        };
        #[cfg(not(feature = "parallel"))]
        let planned: Vec<_> = missing.into_iter().map(|g| (fill(g), g)).collect();
        for (done, group) in planned {
            if !done? {
                group.plan = Some(Arc::new(self.plan(&group.cone.cone, 1)?));
            }
        }
        Ok(())
    }

    fn fits_alone(&self, refused: &PrismError) -> bool {
        matches!(refused, PrismError::ResourceLimit(r)
            if r.resource == ResourceKind::HostBytes
                && r.required <= self.options.max_workspace_bytes as u128)
    }

    fn plan(&self, cone: &Cone, shares: usize) -> Result<ConePlan> {
        match self.options.route {
            ChronosRoute::Folded => self.folded(cone).map(ConePlan::Folded),
            ChronosRoute::Parity => self.parity(cone, shares),
            ChronosRoute::Quotient => self.quotient(cone, shares),
            ChronosRoute::Auto => match self.folded(cone) {
                Ok(plan) => Ok(ConePlan::Folded(plan)),
                Err(refused) => self.parity(cone, shares).map_err(|parity| {
                    if shares > 1 && self.fits_alone(&parity) {
                        parity
                    } else {
                        refused
                    }
                }),
            },
        }
    }

    fn folded(&self, cone: &Cone) -> Result<FoldPlan> {
        let options = self.options;
        let refuse = |resource, required, limit| {
            over_limit(
                "the contraction of a causal cone".into(),
                resource,
                required,
                limit,
            )
        };
        let plan = FoldPlan::new(cone, options.order_restarts, options.seed, self.max_bits);
        let plan = plan.map_err(|bits| {
            let (required, limit) = (pow2(bits as usize), pow2(self.max_bits as usize));
            refuse(ResourceKind::Elements, required, limit)
        })?;
        let (bytes, limit) = (
            plan.sizes.value_bytes(),
            options.max_workspace_bytes as u128,
        );
        if bytes > limit {
            return Err(refuse(ResourceKind::HostBytes, bytes, limit));
        }
        Ok(plan)
    }

    fn parity(&self, cone: &Cone, shares: usize) -> Result<ConePlan> {
        if cone.roots != 2 {
            return Err(PrismError::IncompatibleBackend {
                backend: "Chronos".into(),
                reason: "the parity route measures pairs of vertices".into(),
            });
        }
        let limits = ParityLimits {
            max_product_bits: self.max_bits as usize,
            max_bytes: self.options.max_workspace_bytes / shares,
            restarts: self.options.order_restarts,
            ..ParityLimits::default()
        };
        let depth = cone.depth as usize;
        let n = cone.num_vertices();
        let plan = ParityPlan::compile(n, &cone.edges, (0, 1), &cone.dist, depth, &limits)
            .map_err(refused)?;
        Ok(ConePlan::Parity(Box::new(plan)))
    }

    /// Half the memory is for the compiled graphs, which stay, and half for buffers.
    fn quotient(&self, cone: &Cone, shares: usize) -> Result<ConePlan> {
        let half = self.options.max_workspace_bytes / 2;
        let compiled = quotient::compile(cone, self.weights, half / shares)?;
        let bytes = compiled.report().graph_bytes;
        let held = self.graphs.fetch_add(bytes, Ordering::Relaxed) + bytes;
        if held > half {
            return Err(over_limit(
                "the Pauli graphs of all causal cones".into(),
                ResourceKind::HostBytes,
                2 * held as u128,
                self.options.max_workspace_bytes as u128,
            ));
        }
        Ok(ConePlan::Quotient(Box::new(compiled)))
    }
}

pub(super) fn threads() -> u128 {
    #[cfg(feature = "parallel")]
    return rayon::current_num_threads() as u128;
    #[cfg(not(feature = "parallel"))]
    1
}
