//! Groups of causal cones that share one contraction.

use std::sync::Arc;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::classes::ColoredCone;
use super::cone::Cone;
use super::plan::ConePlan;
use crate::hash::FxHashMap;

/// Cones sharing one contraction.
#[derive(Debug, Clone)]
pub(super) struct Group {
    pub(super) cone: ColoredCone,
    pub(super) plan: Option<Arc<ConePlan>>,
}

/// Groups found so far, indexed by the key isomorphic cones share.
pub(super) struct Grouping {
    pub(super) groups: Vec<Group>,
    by_key: FxHashMap<u64, Vec<u32>>,
}

impl Grouping {
    pub(super) fn new(groups: Vec<Group>) -> Self {
        let mut by_key: FxHashMap<u64, Vec<u32>> = FxHashMap::default();
        for (i, group) in groups.iter().enumerate() {
            by_key.entry(group.cone.key).or_default().push(i as u32);
        }
        Self { groups, by_key }
    }

    fn find(&self, cone: &ColoredCone) -> Option<u32> {
        let candidates = self.by_key.get(&cone.key)?;
        candidates
            .iter()
            .copied()
            .find(|&g| cone.is_isomorphic(&self.groups[g as usize].cone))
    }

    /// Append the group of each cone to `out`, opening new groups in input order.
    pub(super) fn assign(&mut self, cones: Vec<Cone>, group_cones: bool, out: &mut Vec<u32>) {
        let color = |cone: Cone| {
            let cone = ColoredCone::new(cone);
            let found = if group_cones { self.find(&cone) } else { None };
            (cone, found)
        };
        #[cfg(feature = "parallel")]
        let colored: Vec<_> = cones.into_par_iter().map(color).collect();
        #[cfg(not(feature = "parallel"))]
        let colored: Vec<_> = cones.into_iter().map(color).collect();
        for (cone, found) in colored {
            let found = found.or_else(|| if group_cones { self.find(&cone) } else { None });
            out.push(found.unwrap_or_else(|| {
                let group = self.groups.len() as u32;
                self.by_key.entry(cone.key).or_default().push(group);
                self.groups.push(Group { cone, plan: None });
                group
            }));
        }
    }
}
