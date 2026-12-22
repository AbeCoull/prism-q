//! Qubit order an [`MpsBackend`] chain starts in.

use std::sync::Arc;

use super::MpsBackend;
use crate::circuit::Instruction;
use crate::circuit::reorder::{LinearOrder1d, recover_1d_order};

impl MpsBackend {
    /// Start every run in `order`, for a caller that applies its circuit in pieces
    /// `apply_instructions` cannot recover the order from.
    pub(crate) fn set_site_order(&mut self, order: Arc<LinearOrder1d>) {
        self.site_order = Some(order);
    }

    pub(super) fn reset_layout(&mut self) {
        if let Some(order) = &self.site_order {
            debug_assert_eq!(order.old_to_new.len(), self.num_qubits);
            self.logical_to_site.clone_from(&order.old_to_new);
            self.site_to_logical.clone_from(&order.new_to_old);
        } else {
            self.logical_to_site = (0..self.num_qubits).collect();
            self.site_to_logical = (0..self.num_qubits).collect();
        }
    }

    /// Lay a fresh chain out in the order `instructions` recover, unless one was set.
    pub(super) fn recover_layout(&mut self, instructions: &[Instruction]) {
        if self.fresh_zero
            && self.site_order.is_none()
            && let Some(order) = recover_1d_order(self.num_qubits, instructions, None)
        {
            self.logical_to_site = order.old_to_new;
            self.site_to_logical = order.new_to_old;
        }
    }
}
