//! SVG coordinate and column layout calculation.

use std::collections::HashSet;

use super::super::layout::{OpKind, PlacedOp, WireRows};
use super::*;

pub(super) const CLASSICAL_WIRE_SPACING: f64 = 30.0;
pub(super) const ELLIPSIS_GAP: f64 = 40.0;

pub(super) struct PositionedOp<'a> {
    pub(super) op: &'a PlacedOp,
    pub(super) moment: usize,
    pub(super) x: f64,
    pub(super) condition: Option<Box<feedback::Label>>,
}

pub(super) fn measure_width(opts: &SvgOptions) -> f64 {
    opts.gate_min_width.max(36.0)
}

pub(super) struct SvgLayout<'a> {
    pub(super) gates: Vec<PositionedOp<'a>>,
    pub(super) categories: HashSet<GateCategory>,
    pub(super) num_qubits: usize,
    pub(super) num_classical_bits: usize,
    pub(super) max_moments: usize,
    pub(super) wires: WireRows,
    pub(super) ellipsis_x: Option<f64>,
    pub(super) stats: String,
    pub(super) circuit_width: f64,
    pub(super) circuit_height: f64,
    pub(super) pad_top: f64,
    pub(super) classical_gap: f64,
    pub(super) topo_edges: Vec<TopoEdge>,
    pub(super) has_topo: bool,
    pub(super) topo_diameter: f64,
    pub(super) total_width: f64,
    pub(super) total_height: f64,
}

impl SvgLayout<'_> {
    pub(super) fn wire_y(&self, row: usize, opts: &SvgOptions) -> f64 {
        self.pad_top + row as f64 * opts.wire_spacing
    }

    pub(super) fn classical_y(&self, cbit: usize, opts: &SvgOptions) -> f64 {
        self.wire_y(self.wires.qubits.len() - 1, opts)
            + self.classical_gap
            + cbit as f64 * CLASSICAL_WIRE_SPACING
    }
}

/// Lay out the diagram, or `None` when no qubit wire would be drawn.
pub(super) fn layout<'a>(
    moments: &'a [Vec<PlacedOp>],
    num_qubits: usize,
    num_classical_bits: usize,
    opts: &SvgOptions,
) -> Option<SvgLayout<'a>> {
    if moments.is_empty() || num_qubits == 0 {
        return None;
    }

    let content_columns: Vec<usize> = moments
        .iter()
        .enumerate()
        .filter_map(|(i, moment)| moment.iter().any(|op| !op.is_boundary()).then_some(i))
        .collect();
    let max_moments = opts
        .max_moments
        .unwrap_or(content_columns.len())
        .min(content_columns.len());
    let moment_end = if max_moments < content_columns.len() {
        max_moments
            .checked_sub(1)
            .map_or(0, |i| content_columns[i] + 1)
    } else {
        moments.len()
    };
    let moments = &moments[..moment_end];
    let content_columns = &content_columns[..max_moments];

    let wires = WireRows::new(moments, num_qubits, opts.show_idle_wires, opts.max_qubits);
    let num_rows = wires.qubits.len();
    if num_rows == 0 {
        return None;
    }

    let ellipsis = opts.ellipsis_mode.and_then(|(first, last)| {
        if first.saturating_add(last) < content_columns.len() {
            let first_end = first.checked_sub(1).map_or(0, |i| content_columns[i] + 1);
            let last_start = if last == 0 {
                moments.len()
            } else {
                content_columns[content_columns.len() - last]
            };
            Some((first_end, last_start))
        } else {
            None
        }
    });

    let mut gates = Vec::new();
    let mut cx_pos = opts.padding_left;
    let mut ellipsis_x = None;
    for (i, moment) in moments.iter().enumerate() {
        if let Some((first_end, last_start)) = ellipsis {
            if i == first_end {
                ellipsis_x = Some(cx_pos);
                cx_pos += ELLIPSIS_GAP;
            }
            if i >= first_end && i < last_start {
                continue;
            }
        }
        let start = gates.len();
        let mut shared = 0.0_f64;
        for op in moment.iter().filter(|op| wires.visible(op)) {
            let mut condition = None;
            match &op.kind {
                OpKind::Measure { .. } => {}
                OpKind::Conditional(guard) => {
                    condition = Some(Box::new(feedback::Label::new(op, &guard.condition, opts)));
                }
                OpKind::Barrier | OpKind::Save => {
                    shared = opts.moment_width * 0.4;
                    if !opts.show_barriers {
                        continue;
                    }
                }
                _ => {
                    let label = if matches!(op.kind, OpKind::Controlled { .. }) {
                        controlled_target_label(op)
                    } else {
                        gate_label(op)
                    };
                    shared = shared
                        .max(gate_width(&label, opts) + LABEL_GAP)
                        .max(opts.moment_width);
                }
            }
            gates.push(PositionedOp {
                op,
                moment: i,
                x: 0.0,
                condition,
            });
        }

        // Each vertical path to a classical wire needs its own lane after the shared column.
        let center = cx_pos + shared / 2.0;
        cx_pos += shared;
        for gate in &mut gates[start..] {
            let width = if let Some(label) = &gate.condition {
                label.width
            } else if matches!(gate.op.kind, OpKind::Measure { .. }) {
                measure_width(opts)
            } else {
                gate.x = center;
                continue;
            };
            let lane = (width + LABEL_GAP * 2.0).max(opts.moment_width);
            gate.x = cx_pos + lane / 2.0;
            cx_pos += lane;
        }
    }

    let stats = if opts.show_stats_header {
        let gate_count = moments
            .iter()
            .flatten()
            .filter(|op| !op.is_boundary() && !matches!(op.kind, OpKind::Measure { .. }))
            .count();
        let depth = moments
            .iter()
            .filter(|m| m.iter().any(|op| !op.is_boundary()))
            .count();
        format!(
            "{} qubit{} \u{00b7} {} gate{} \u{00b7} depth {}",
            num_qubits,
            if num_qubits == 1 { "" } else { "s" },
            gate_count,
            if gate_count == 1 { "" } else { "s" },
            depth,
        )
    } else {
        String::new()
    };
    let mut circuit_width = cx_pos + opts.padding_right;
    if opts.show_stats_header {
        circuit_width = circuit_width
            .max(opts.padding_left + label_width(&stats, opts.font_size) + opts.padding_right);
    }
    let mut categories = HashSet::new();
    if opts.show_legend {
        for gate in &gates {
            let op = gate.op;
            if !op.is_boundary() && !matches!(op.kind, OpKind::Swap) {
                categories.insert(category(op));
            }
        }
        let font = opts.font_size * 0.92;
        let legend_width: f64 = LEGEND_ORDER
            .iter()
            .filter(|c| categories.contains(c))
            .map(|cat| legend_item_width(cat, font))
            .sum();
        circuit_width = circuit_width.max(opts.padding_left + legend_width + opts.padding_right);
    }
    let header_extra = if opts.show_stats_header {
        opts.font_size + opts.gate_height / 2.0 + LABEL_GAP
    } else {
        0.0
    };
    let legend_extra = if opts.show_legend {
        let swatch_h = opts.font_size * 0.92 * 0.9;
        4.0 + swatch_h + 8.0 + opts.padding_bottom * 0.5
    } else {
        0.0
    };
    let pad_top = opts.padding_top + header_extra;
    let classical_gap = opts.gate_height / 2.0 + 24.0;
    let classical_extra = if num_classical_bits > 0 {
        classical_gap + (num_classical_bits as f64 - 1.0) * CLASSICAL_WIRE_SPACING + 10.0
    } else {
        0.0
    };
    let circuit_height = pad_top
        + (num_rows as f64 - 1.0) * opts.wire_spacing
        + classical_extra
        + opts.padding_bottom;

    let topo_edges = if opts.show_topology {
        extract_topology(moments, num_qubits)
    } else {
        Vec::new()
    };
    let has_topo = opts.show_topology && !topo_edges.is_empty();
    let topo_diameter = if has_topo {
        (circuit_height - pad_top - opts.padding_bottom).clamp(80.0, 200.0)
    } else {
        0.0
    };
    let topo_extra = if has_topo { topo_diameter + 40.0 } else { 0.0 };

    let total_width = circuit_width + topo_extra;
    let total_height = circuit_height + legend_extra;

    Some(SvgLayout {
        gates,
        categories,
        num_qubits,
        num_classical_bits,
        max_moments,
        wires,
        ellipsis_x,
        stats,
        circuit_width,
        circuit_height,
        pad_top,
        classical_gap,
        topo_edges,
        has_topo,
        topo_diameter,
        total_width,
        total_height,
    })
}
