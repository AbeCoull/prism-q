//! SVG rendering for circuit diagrams and gate-density heatmaps:
//! [`Circuit::to_svg`] and [`Circuit::to_svg_heatmap`], configured through
//! [`SvgOptions`].

mod emit;
mod feedback;
mod heatmap;
mod layout;
mod theme;

use super::layout::{PlacedOp, assign_moments, barrier_columns};
use crate::circuit::Circuit;
use emit::*;
use heatmap::*;
use layout::*;
pub use theme::SvgOptions;
use theme::*;

impl Circuit {
    /// Render the circuit as a self-contained SVG wire diagram.
    pub fn to_svg(&self, opts: &SvgOptions) -> String {
        let moments = barrier_columns(assign_moments(self), true);
        render_svg(&moments, self.num_qubits, self.num_classical_bits, opts)
    }

    /// Render the gate-density heatmap (qubits by moments) as self-contained
    /// SVG with marginal activity bars and a color legend.
    pub fn to_svg_heatmap(&self, opts: &SvgOptions) -> String {
        let moments = assign_moments(self);
        render_svg_heatmap(&moments, self.num_qubits, opts)
    }
}

#[cfg(test)]
mod tests;
