//! SVG rendering for circuit diagrams and gate-density heatmaps:
//! [`Circuit::to_svg`] and [`Circuit::to_svg_heatmap`], configured through
//! [`SvgOptions`].

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fmt::Write;

use super::layout::{Heatmap, OpKind, PlacedOp, WireRows, assign_moments, barrier_columns};
use crate::circuit::Circuit;
use crate::gates::Gate;

mod feedback;

const GATE_CORNER_RADIUS: f64 = 0.0;
const LABEL_GAP: f64 = 8.0;
const CHAR_WIDTH_FACTOR: f64 = 0.62;
const LABEL_PADDING: f64 = 16.0;

/// Layout and theme options for SVG rendering of a [`Circuit`].
///
/// All lengths are in SVG user units. `Default` gives the light theme with
/// animations off and every annotation layer (legend, header, topology) off.
pub struct SvgOptions {
    pub wire_spacing: f64,
    /// Minimum width of a moment column; wide gate labels stretch it.
    pub moment_width: f64,
    pub gate_height: f64,
    pub gate_min_width: f64,
    /// Margin on the left edge, containing the qubit labels.
    pub padding_left: f64,
    pub padding_top: f64,
    pub padding_right: f64,
    pub padding_bottom: f64,
    /// Base font size in pixels.
    pub font_size: f64,
    pub control_radius: f64,
    pub max_moments: Option<usize>,
    pub max_qubits: Option<usize>,
    pub show_idle_wires: bool,
    pub show_barriers: bool,
    pub dark_mode: bool,
    /// Embed both themes, switched by `prefers-color-scheme`; overrides `dark_mode`.
    pub auto_theme: bool,
    /// Include CSS animations; a `prefers-reduced-motion` query disables them.
    pub animate: bool,
    /// Append a gate-category color legend below the circuit.
    pub show_legend: bool,
    /// Add a qubit, gate, and depth summary line above the circuit.
    pub show_stats_header: bool,
    /// Shrink spacing, padding, and font sizes for dense embedding.
    pub compact: bool,
    /// `Some((first, last))` draws only the first and last moments with an
    /// ellipsis gap between them; ignored when the circuit already fits.
    pub ellipsis_mode: Option<(usize, usize)>,
    /// Append a circular qubit-connectivity graph beside the circuit.
    pub show_topology: bool,
}

impl Default for SvgOptions {
    fn default() -> Self {
        Self {
            wire_spacing: 64.0,
            moment_width: 72.0,
            gate_height: 46.0,
            gate_min_width: 46.0,
            padding_left: 64.0,
            padding_top: 32.0,
            padding_right: 24.0,
            padding_bottom: 32.0,
            font_size: 20.0,
            control_radius: 4.2,
            max_moments: None,
            max_qubits: None,
            show_idle_wires: true,
            show_barriers: true,
            dark_mode: false,
            auto_theme: false,
            animate: false,
            show_legend: false,
            show_stats_header: false,
            compact: false,
            ellipsis_mode: None,
            show_topology: false,
        }
    }
}

struct GateStyle {
    fill: &'static str,
    stroke: &'static str,
    text: &'static str,
}

struct Theme {
    bg: &'static str,
    wire: &'static str,
    text: &'static str,
    control_dot: &'static str,
    control_border: &'static str,
    swap_stroke: &'static str,
    barrier: &'static str,
    standard: GateStyle,
    parametric: GateStyle,
    phase: GateStyle,
    controlled: GateStyle,
    measure: GateStyle,
    multi: GateStyle,
}

const LIGHT: Theme = Theme {
    bg: "#faf7ec",
    wire: "#797b72",
    text: "#1e252d",
    control_dot: "#1e252d",
    control_border: "#faf7ec",
    swap_stroke: "#1e252d",
    barrier: "#9b9586",
    standard: GateStyle {
        fill: "#202832",
        stroke: "#202832",
        text: "#fffdf4",
    },
    parametric: GateStyle {
        fill: "#d9e6fa",
        stroke: "#214f9c",
        text: "#143d84",
    },
    phase: GateStyle {
        fill: "#f5ce60",
        stroke: "#795215",
        text: "#49310a",
    },
    controlled: GateStyle {
        fill: "#faf7ec",
        stroke: "#202832",
        text: "#202832",
    },
    measure: GateStyle {
        fill: "#b73e22",
        stroke: "#932f18",
        text: "#fff7e9",
    },
    multi: GateStyle {
        fill: "#e2dfd5",
        stroke: "#5b544b",
        text: "#352f29",
    },
};

const DARK: Theme = Theme {
    bg: "#181e26",
    wire: "#88919a",
    text: "#f6efdc",
    control_dot: "#f6efdc",
    control_border: "#181e26",
    swap_stroke: "#f6efdc",
    barrier: "#767774",
    standard: GateStyle {
        fill: "#f3ead6",
        stroke: "#f3ead6",
        text: "#1c232d",
    },
    parametric: GateStyle {
        fill: "#233c68",
        stroke: "#93baff",
        text: "#dfeaff",
    },
    phase: GateStyle {
        fill: "#f0bd4c",
        stroke: "#f8d781",
        text: "#322616",
    },
    controlled: GateStyle {
        fill: "#181e26",
        stroke: "#f2ead8",
        text: "#f2ead8",
    },
    measure: GateStyle {
        fill: "#f2865b",
        stroke: "#fda37e",
        text: "#351e19",
    },
    multi: GateStyle {
        fill: "#3d4146",
        stroke: "#b8b3a8",
        text: "#f6efdc",
    },
};

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum GateCategory {
    Standard,
    Parametric,
    Phase,
    Controlled,
    Measure,
    Multi,
}

impl GateCategory {
    fn css_class(&self) -> &'static str {
        match self {
            Self::Standard => "gate-std",
            Self::Parametric => "gate-par",
            Self::Phase => "gate-pha",
            Self::Controlled => "gate-ctrl",
            Self::Measure => "gate-meas",
            Self::Multi => "gate-mfus",
        }
    }

    fn display_name(&self) -> &'static str {
        match self {
            Self::Standard => "Standard",
            Self::Parametric => "Parametric",
            Self::Phase => "Phase",
            Self::Controlled => "Controlled",
            Self::Measure => "Measure",
            Self::Multi => "Fused",
        }
    }

    fn css_prefix(&self) -> &'static str {
        match self {
            Self::Standard => "std",
            Self::Parametric => "par",
            Self::Phase => "pha",
            Self::Controlled => "ctrl",
            Self::Measure => "meas",
            Self::Multi => "mfus",
        }
    }
}

impl Theme {
    fn emit_css_vars(&self, svg: &mut String) {
        let _ = write!(
            svg,
            "--bg:{};--wire:{};--text:{};--ctrl-dot:{};--ctrl-bdr:{};--swap:{};--barrier:{};",
            self.bg,
            self.wire,
            self.text,
            self.control_dot,
            self.control_border,
            self.swap_stroke,
            self.barrier,
        );
        for (prefix, sty) in [
            ("std", &self.standard),
            ("par", &self.parametric),
            ("pha", &self.phase),
            ("ctrl", &self.controlled),
            ("meas", &self.measure),
            ("mfus", &self.multi),
        ] {
            let _ = write!(
                svg,
                "--{prefix}-fill:{};--{prefix}-str:{};--{prefix}-txt:{};",
                sty.fill, sty.stroke, sty.text,
            );
        }
    }
}

fn classify_gate(gate: Option<&Gate>) -> GateCategory {
    match gate {
        Some(Gate::S | Gate::T | Gate::Sdg | Gate::Tdg | Gate::P(_)) => GateCategory::Phase,
        Some(Gate::Rx(_) | Gate::Ry(_) | Gate::Rz(_) | Gate::Rzz(_)) => GateCategory::Parametric,
        _ => GateCategory::Standard,
    }
}

fn heatmap_stops(dark_mode: bool) -> [(f64, f64, f64); 5] {
    if dark_mode {
        [
            (24.0, 30.0, 38.0),
            (44.0, 69.0, 104.0),
            (69.0, 110.0, 165.0),
            (118.0, 164.0, 222.0),
            (187.0, 216.0, 255.0),
        ]
    } else {
        [
            (250.0, 247.0, 236.0),
            (190.0, 209.0, 235.0),
            (126.0, 163.0, 210.0),
            (64.0, 111.0, 179.0),
            (26.0, 65.0, 130.0),
        ]
    }
}

fn heatmap_color(t: f64, dark_mode: bool) -> String {
    let t = t.clamp(0.0, 1.0);
    let stops = heatmap_stops(dark_mode);
    let idx = t * 4.0;
    let i = (idx as usize).min(3);
    let f = idx - i as f64;
    let r = (stops[i].0 + f * (stops[i + 1].0 - stops[i].0)).clamp(0.0, 255.0) as u8;
    let g = (stops[i].1 + f * (stops[i + 1].1 - stops[i].1)).clamp(0.0, 255.0) as u8;
    let b = (stops[i].2 + f * (stops[i + 1].2 - stops[i].2)).clamp(0.0, 255.0) as u8;
    format!("#{r:02x}{g:02x}{b:02x}")
}

fn escape_xml(s: &str) -> std::borrow::Cow<'_, str> {
    if !s.contains(&['<', '>', '&', '"', '\''][..]) {
        return std::borrow::Cow::Borrowed(s);
    }
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '&' => out.push_str("&amp;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(c),
        }
    }
    std::borrow::Cow::Owned(out)
}

fn label_width(label: &str, font_size: f64) -> f64 {
    label.chars().count() as f64 * font_size * CHAR_WIDTH_FACTOR + LABEL_PADDING
}

fn parameter_parts(label: &str) -> Option<(&str, &str)> {
    let (name, value) = label.split_once('(')?;
    if !matches!(name, "Rx" | "Ry" | "Rz" | "Rzz" | "P") {
        return None;
    }
    Some((name, value.strip_suffix(')')?))
}

fn display_parameter(value: &str) -> Cow<'_, str> {
    let Ok(angle) = value.parse::<f64>() else {
        return Cow::Borrowed(value);
    };
    if angle == 0.0 {
        return Cow::Borrowed("0");
    }
    if angle.abs() < 0.001 {
        return Cow::Owned(format!("{angle:.2e}"));
    }
    let rounded = format!("{angle:.3}");
    Cow::Owned(
        rounded
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_owned(),
    )
}

fn gate_label(op: &PlacedOp) -> Cow<'_, str> {
    if let Some((name, value)) = parameter_parts(&op.label)
        && !value.contains('π')
        && let Some(
            Gate::Rx(angle) | Gate::Ry(angle) | Gate::Rz(angle) | Gate::P(angle) | Gate::Rzz(angle),
        ) = op.gate.as_ref()
    {
        return Cow::Owned(format!("{name}({angle})"));
    }
    Cow::Borrowed(&op.label)
}

fn gate_width(label: &str, opts: &SvgOptions) -> f64 {
    let width = if let Some((name, value)) = parameter_parts(label) {
        label_width(name, opts.font_size).max(label_width(
            &display_parameter(value),
            (opts.font_size * 0.6).max(8.0),
        ))
    } else {
        label_width(label, opts.font_size)
    };
    width.max(opts.gate_min_width)
}

fn category(op: &PlacedOp) -> GateCategory {
    match op.kind {
        OpKind::MultiFused => GateCategory::Multi,
        OpKind::Measure { .. } | OpKind::Reset => GateCategory::Measure,
        OpKind::Controlled { .. } => controlled_category(op),
        _ => classify_gate(op.gate.as_ref()),
    }
}

fn controlled_category(op: &PlacedOp) -> GateCategory {
    if op.gate.as_ref().and_then(Gate::controlled_phase).is_some() {
        GateCategory::Phase
    } else {
        GateCategory::Controlled
    }
}

fn controlled_target_label(op: &PlacedOp) -> Cow<'_, str> {
    if let Some(phase) = op.gate.as_ref().and_then(Gate::controlled_phase) {
        let angle = phase.arg();
        let label = Gate::P(angle).to_string();
        return Cow::Owned(if label.contains('π') {
            label
        } else {
            format!("P({angle})")
        });
    }
    Cow::Borrowed(if op.label == "CX" {
        "CX"
    } else {
        op.target_label()
    })
}

fn emit_theme_vars(svg: &mut String, theme: &Theme, auto_theme: bool) {
    let _ = write!(svg, "<style>.pq-circuit{{");
    if auto_theme {
        LIGHT.emit_css_vars(svg);
    } else {
        theme.emit_css_vars(svg);
    }
    let _ = write!(svg, "}}");
    if auto_theme {
        let _ = write!(svg, "@media(prefers-color-scheme:dark){{.pq-circuit{{");
        DARK.emit_css_vars(svg);
        let _ = write!(svg, "}}}}");
    }
}

fn empty_svg(theme: &Theme) -> String {
    format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"200\" height=\"60\" viewBox=\"0 0 200 60\">\
         <rect width=\"100%\" height=\"100%\" fill=\"{}\"/>\
         <text x=\"100\" y=\"35\" text-anchor=\"middle\" \
         font-family=\"monospace\" font-size=\"14\" fill=\"{}\">empty circuit</text>\
         </svg>",
        theme.bg, theme.text,
    )
}

fn tooltip(op: &PlacedOp, label: Option<&feedback::Label>) -> String {
    let qs: Vec<String> = op.qubits.iter().map(|q| format!("q[{q}]")).collect();
    let mut tip = match &op.kind {
        OpKind::Controlled { controls, target } => {
            let ctrls: Vec<String> = controls.iter().map(|c| format!("q[{c}]")).collect();
            format!(
                "{}: ctrl {} → target q[{}]",
                controlled_target_label(op),
                ctrls.join(", "),
                target
            )
        }
        OpKind::Swap => format!("SWAP {} ↔ {}", qs[0], qs[1]),
        OpKind::Measure { cbit } => format!("Measure {} → c[{}]", qs[0], cbit),
        OpKind::Save => format!("Save {} on {}", op.label, qs.join(", ")),
        OpKind::Barrier => format!("Barrier on {}", qs.join(", ")),
        OpKind::Conditional(condition) => {
            format!(
                "{} on {} {}",
                gate_label(op),
                qs.join(", "),
                label.map_or_else(
                    || Cow::Owned(feedback::predicate(condition)),
                    |label| Cow::Borrowed(&label.predicate)
                )
            )
        }
        _ => format!("{} on {}", gate_label(op), qs.join(", ")),
    };
    let angle = match op.gate.as_ref() {
        Some(
            Gate::Rx(angle) | Gate::Ry(angle) | Gate::Rz(angle) | Gate::P(angle) | Gate::Rzz(angle),
        ) => Some(*angle),
        Some(gate) => gate.controlled_phase().map(|phase| phase.arg()),
        None => None,
    };
    if let Some(angle) = angle {
        let _ = write!(tip, "; angle {angle} rad");
    }
    tip
}

const CLASSICAL_WIRE_SPACING: f64 = 30.0;
const ELLIPSIS_GAP: f64 = 40.0;

struct PositionedOp<'a> {
    op: &'a PlacedOp,
    moment: usize,
    x: f64,
    condition: Option<Box<feedback::Label>>,
}

fn measure_width(opts: &SvgOptions) -> f64 {
    opts.gate_min_width.max(36.0)
}

struct SvgLayout<'a> {
    gates: Vec<PositionedOp<'a>>,
    categories: HashSet<GateCategory>,
    num_qubits: usize,
    num_classical_bits: usize,
    max_moments: usize,
    wires: WireRows,
    ellipsis_x: Option<f64>,
    stats: String,
    circuit_width: f64,
    circuit_height: f64,
    pad_top: f64,
    classical_gap: f64,
    topo_edges: Vec<TopoEdge>,
    has_topo: bool,
    topo_diameter: f64,
    total_width: f64,
    total_height: f64,
}

impl SvgLayout<'_> {
    fn wire_y(&self, row: usize, opts: &SvgOptions) -> f64 {
        self.pad_top + row as f64 * opts.wire_spacing
    }

    fn classical_y(&self, cbit: usize, opts: &SvgOptions) -> f64 {
        self.wire_y(self.wires.qubits.len() - 1, opts)
            + self.classical_gap
            + cbit as f64 * CLASSICAL_WIRE_SPACING
    }
}

/// Lay out the diagram, or `None` when no qubit wire would be drawn.
fn layout<'a>(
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
                OpKind::Conditional(test) => {
                    condition = Some(Box::new(feedback::Label::new(op, test, opts)));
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

/// Write the root element, marker defs, stylesheet, background layer and stats line.
fn emit_header_defs(svg: &mut String, l: &SvgLayout, theme: &Theme, opts: &SvgOptions) {
    let total_width = l.total_width;
    let total_height = l.total_height;
    let num_qubits = l.num_qubits;
    let max_moments = l.max_moments;
    let stats = &l.stats;
    let _ = writeln!(
        svg,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{total_width:.1}\" height=\"{total_height:.1}\" \
         viewBox=\"0 0 {:.1} {:.1}\" \
         class=\"pq-circuit\" role=\"img\" aria-label=\"Quantum circuit: {} qubits, {} moments\">",
        total_width, total_height, num_qubits, max_moments,
    );

    let _ = write!(svg, "<defs>");
    let _ = write!(
        svg,
        "<marker id=\"arrow-meas\" viewBox=\"0 0 6 6\" refX=\"3\" refY=\"3\" \
         markerWidth=\"6\" markerHeight=\"6\" orient=\"auto-start-reverse\">\
         <path d=\"M 0 0 L 6 3 L 0 6 z\" fill=\"var(--meas-str)\"/></marker>",
    );
    let _ = writeln!(svg, "</defs>");

    emit_theme_vars(svg, theme, opts.auto_theme);
    let anim_gate = if opts.animate {
        "animation:gate-in 0.3s ease both;"
    } else {
        ""
    };
    let _ = write!(
        svg,
        ".pq-circuit{{font-size:{:.0}px;}}\
         .pq-circuit text{{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;\
         text-rendering:optimizeLegibility;\
         font-variant-numeric:tabular-nums;}}\
         .pq-circuit .gate .gate-name{{font-family:Arial,Helvetica,sans-serif;font-weight:700;}}\
         .pq-circuit .gate .gate-label{{font-family:Arial,Helvetica,sans-serif;font-weight:600;}}\
         .pq-circuit .gate .gate-param{{font-weight:600;}}\
         .pq-circuit .gate .predicate{{fill:var(--text);}}\
         .pq-circuit .gate .predicate-band{{fill:var(--bg);stroke:none;}}\
         .pq-circuit .gate,.pq-circuit .ctrl{{{anim_gate}}}",
        opts.font_size,
    );
    for prefix in ["std", "par", "pha", "ctrl", "meas", "mfus"] {
        let _ = write!(
            svg,
            ".pq-circuit .gate-{prefix} rect,.pq-circuit .gate-{prefix} circle\
             {{fill:var(--{prefix}-fill);stroke:var(--{prefix}-str);}}\
             .pq-circuit .gate-{prefix} text{{fill:var(--{prefix}-txt);}}",
        );
    }
    let _ = write!(
        svg,
        ".pq-circuit .gate-ctrl line{{stroke:var(--ctrl-str);}}\
         .pq-circuit .gate-meas path,.pq-circuit .gate-meas line{{stroke:var(--meas-txt);}}"
    );
    let _ = write!(
        svg,
        ".pq-circuit .qlabel{{font-family:Cambria,'Times New Roman',serif;}}\
         .pq-circuit .stats{{font-family:Arial,Helvetica,sans-serif;}}\
         .pq-circuit .qlabel{{fill:var(--text);font-weight:600;}}\
         .pq-circuit .qlabel:not([font-size]){{font-size:{:.1}px;}}",
        opts.font_size * 0.92,
    );
    if opts.animate {
        let _ = write!(
            svg,
            "@keyframes gate-in{{from{{opacity:0;transform:translateY(4px)}}\
             to{{opacity:1;transform:translateY(0)}}}}"
        );
        let max_m = l.gates.last().map_or(0, |g| (g.moment + 1).min(50));
        for i in 0..=max_m {
            let _ = write!(svg, ".pq-circuit .m{i}{{animation-delay:{}ms}}", i * 30);
        }
        let _ = write!(
            svg,
            "@keyframes wire-flow{{to{{stroke-dashoffset:-12}}}}\
             .pq-circuit .wire-anim{{stroke-dasharray:1 11;animation:wire-flow 2s linear infinite;}}"
        );
        let _ = write!(
            svg,
            "@media(prefers-reduced-motion:reduce){{\
             .pq-circuit .gate,.pq-circuit .ctrl{{animation:none!important;}}\
             .pq-circuit .wire-anim{{animation:none!important;stroke-dasharray:none;}}}}"
        );
    }
    let _ = writeln!(svg, "</style>");

    svg.push_str("<g id=\"layer-bg\" role=\"presentation\">\n");
    let _ = writeln!(
        svg,
        "<rect width=\"100%\" height=\"100%\" fill=\"var(--bg)\"/>",
    );
    svg.push_str("</g>\n");

    if opts.show_stats_header {
        let _ = writeln!(
            svg,
            "<text x=\"{:.1}\" y=\"{:.1}\" class=\"stats\" font-size=\"{:.1}px\" \
             fill=\"var(--text)\" dominant-baseline=\"central\">{stats}</text>",
            opts.padding_left,
            opts.padding_top + opts.font_size / 2.0,
            opts.font_size,
        );
    }
}

/// Write the wire layer: qubit labels and wires, then the classical register.
fn emit_wires(svg: &mut String, l: &SvgLayout, opts: &SvgOptions) {
    svg.push_str("<g id=\"layer-wires\">\n");
    for (row, &q) in l.wires.qubits.iter().enumerate() {
        let y = l.wire_y(row, opts);
        emit_register_label(svg, "q", q, opts.padding_left - LABEL_GAP, y, opts);
    }
    let wire_end = l.circuit_width - opts.padding_right;
    let wire_extra = if opts.animate {
        "class=\"wire-anim\""
    } else {
        "shape-rendering=\"crispEdges\""
    };
    for row in 0..l.wires.qubits.len() {
        let y = l.wire_y(row, opts);
        let _ = writeln!(
            svg,
            "<line x1=\"{:.1}\" y1=\"{:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" \
             stroke=\"var(--wire)\" stroke-width=\"1\" stroke-linecap=\"round\" \
             {wire_extra}/>",
            opts.padding_left, y, wire_end, y,
        );
    }
    emit_classical(svg, l, opts);
    svg.push_str("</g>\n");
}

/// Write each classical bit's label and double wire.
fn emit_classical(svg: &mut String, l: &SvgLayout, opts: &SvgOptions) {
    let wire_end = l.circuit_width - opts.padding_right;
    for c in 0..l.num_classical_bits {
        let cy = l.classical_y(c, opts);
        emit_register_label(svg, "c", c, opts.padding_left - LABEL_GAP, cy, opts);
        let _ = writeln!(
            svg,
            "<line x1=\"{:.1}\" y1=\"{:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" \
             stroke=\"var(--wire)\" stroke-width=\"0.9\" stroke-linecap=\"round\"/>",
            opts.padding_left,
            cy - 1.5,
            wire_end,
            cy - 1.5,
        );
        let _ = writeln!(
            svg,
            "<line x1=\"{:.1}\" y1=\"{:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" \
             stroke=\"var(--wire)\" stroke-width=\"0.9\" stroke-linecap=\"round\"/>",
            opts.padding_left,
            cy + 1.5,
            wire_end,
            cy + 1.5,
        );
    }
}

fn emit_moment_ops(svg: &mut String, l: &SvgLayout, opts: &SvgOptions) {
    svg.push_str("<g id=\"layer-gates\">\n");
    let num_classical_bits = l.num_classical_bits;
    let wire_y = |row: usize| -> f64 { l.wire_y(row, opts) };
    let classical_y = |cbit: usize| -> f64 { l.classical_y(cbit, opts) };
    if let Some(x) = l.ellipsis_x {
        let ecx = x + ELLIPSIS_GAP / 2.0;
        for row in 0..l.wires.qubits.len() {
            let y = wire_y(row);
            let _ = writeln!(
                svg,
                "<text x=\"{ecx:.1}\" y=\"{y:.1}\" text-anchor=\"middle\" \
                 dominant-baseline=\"central\" fill=\"var(--wire)\" \
                 font-size=\"{:.0}px\">\u{22ef}</text>",
                opts.font_size + 4.0,
            );
        }
    }

    for placed in &l.gates {
        let op = placed.op;
        let center_x = placed.x;
        let mc = if opts.animate {
            format!(" m{}", placed.moment.min(50))
        } else {
            String::new()
        };
        let tip_raw = tooltip(op, placed.condition.as_deref());
        let tip = escape_xml(&tip_raw);
        let connector = |svg: &mut String, stroke: &str| {
            if let Some((first, last)) = l.wires.span(op)
                && first != last
            {
                let _ = writeln!(
                    svg,
                    "<line x1=\"{center_x:.1}\" y1=\"{:.1}\" x2=\"{center_x:.1}\" y2=\"{:.1}\" \
                     stroke=\"{stroke}\" stroke-width=\"1\" shape-rendering=\"crispEdges\"/>",
                    wire_y(first),
                    wire_y(last),
                );
            }
        };

        match &op.kind {
            OpKind::Single | OpKind::MultiFused | OpKind::TwoQubit | OpKind::Reset => {
                let cat = category(op);
                if matches!(op.kind, OpKind::TwoQubit) {
                    let stroke = match cat {
                        GateCategory::Standard => "var(--std-str)",
                        GateCategory::Parametric => "var(--par-str)",
                        GateCategory::Phase => "var(--pha-str)",
                        GateCategory::Controlled => "var(--ctrl-str)",
                        GateCategory::Measure => "var(--meas-str)",
                        GateCategory::Multi => "var(--mfus-str)",
                    };
                    connector(svg, stroke);
                }
                let label = gate_label(op);
                let style = GateBoxStyle::solid(&label, cat.css_class(), &tip, &mc);
                for row in l.wires.rows(op) {
                    emit_gate_box(svg, center_x, wire_y(row), opts, style);
                }
            }
            OpKind::Controlled { controls, target } => {
                let cat = controlled_category(op);
                connector(svg, "var(--ctrl-str)");
                for &c in controls {
                    if let Some(row) = l.wires.row_of(c) {
                        let cy = wire_y(row);
                        let _ = writeln!(
                            svg,
                            "<g class=\"ctrl{mc}\"><title>{tip}</title>\
                                 <circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"{:.1}\" \
                                 fill=\"var(--ctrl-dot)\" stroke=\"var(--ctrl-bdr)\" \
                                 stroke-width=\"1\"/></g>",
                            center_x, cy, opts.control_radius,
                        );
                    }
                }

                if let Some(row) = l.wires.row_of(*target) {
                    let cy = wire_y(row);
                    let is_cx = op.label == "CX";
                    if is_cx {
                        emit_cnot_target(svg, center_x, cy, opts, &tip, &mc);
                    } else {
                        let tgt_label = controlled_target_label(op);
                        let cls = cat.css_class();
                        let style = GateBoxStyle::solid(&tgt_label, cls, &tip, &mc);
                        emit_gate_box(svg, center_x, cy, opts, style);
                    }
                }
            }

            OpKind::Swap => {
                connector(svg, "var(--swap)");
                for row in l.wires.rows(op) {
                    emit_swap_cross(svg, center_x, wire_y(row), opts, &tip, &mc);
                }
            }
            OpKind::Barrier | OpKind::Save => {
                if let Some((first, last)) = l.wires.span(op)
                    && first != last
                {
                    let min_y = wire_y(first) - opts.gate_height / 2.0;
                    let max_y = wire_y(last) + opts.gate_height / 2.0;
                    let bar_w = 4.0;
                    let _ = writeln!(
                        svg,
                        "<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{bar_w}\" \
                                 height=\"{:.1}\" rx=\"1\" \
                                 fill=\"var(--barrier)\" fill-opacity=\"0.55\" \
                                 stroke=\"var(--barrier)\" stroke-width=\"0.5\"/>",
                        center_x - bar_w / 2.0,
                        min_y,
                        max_y - min_y,
                    );
                }
            }
            OpKind::Measure { cbit } => {
                let meter_x = center_x;
                if let Some(row) = l.wires.row_of(op.qubits[0]) {
                    let cy = wire_y(row);
                    emit_measure_box(svg, meter_x, cy, opts, &tip, &mc);
                    if *cbit < num_classical_bits {
                        let cbit_y = classical_y(*cbit);
                        let arrow_top = cy + opts.gate_height / 2.0;
                        let _ = writeln!(
                            svg,
                            "<line x1=\"{:.1}\" y1=\"{:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" \
                                 stroke=\"var(--meas-str)\" stroke-width=\"1.25\" \
                                 stroke-dasharray=\"3,3\" marker-end=\"url(#arrow-meas)\"/>",
                            meter_x,
                            arrow_top,
                            meter_x,
                            cbit_y - 1.0,
                        );
                    }
                }
            }

            OpKind::Conditional(condition) => {
                feedback::emit(svg, l, opts, placed, condition, &tip, &mc);
            }
        }
    }

    svg.push_str("</g>\n");
}

fn render_svg(
    moments: &[Vec<PlacedOp>],
    num_qubits: usize,
    num_classical_bits: usize,
    opts: &SvgOptions,
) -> String {
    let compact_opts;
    let opts = if opts.compact {
        compact_opts = SvgOptions {
            wire_spacing: 32.0,
            moment_width: 44.0,
            gate_height: 26.0,
            gate_min_width: 28.0,
            padding_left: 48.0,
            padding_top: 18.0,
            padding_right: 14.0,
            padding_bottom: 18.0,
            font_size: 11.0,
            control_radius: 3.0,
            ..*opts
        };
        &compact_opts
    } else {
        opts
    };

    let theme = if opts.dark_mode { &DARK } else { &LIGHT };

    let Some(l) = layout(moments, num_qubits, num_classical_bits, opts) else {
        return empty_svg(theme);
    };

    let mut svg = String::with_capacity(l.gates.len() * 300 + 4096);
    emit_header_defs(&mut svg, &l, theme, opts);
    emit_wires(&mut svg, &l, opts);
    emit_moment_ops(&mut svg, &l, opts);

    if !l.categories.is_empty() {
        emit_legend(
            &mut svg,
            opts,
            &l.categories,
            l.circuit_height,
            l.total_width,
        );
    }

    if l.has_topo {
        emit_topology(
            &mut svg,
            &l.topo_edges,
            num_qubits,
            l.circuit_width + 20.0,
            l.pad_top,
            l.topo_diameter,
        );
    }

    svg.push_str("</svg>\n");
    svg
}

struct TopoEdge {
    a: usize,
    b: usize,
    weight: usize,
}

fn extract_topology(moments: &[Vec<PlacedOp>], num_qubits: usize) -> Vec<TopoEdge> {
    let mut counts = HashMap::new();
    for moment in moments {
        for op in moment {
            if op.qubits.len() >= 2 {
                match &op.kind {
                    OpKind::Controlled { controls, target } => {
                        for &c in controls {
                            if c < num_qubits && *target < num_qubits {
                                let (a, b) = if c < *target {
                                    (c, *target)
                                } else {
                                    (*target, c)
                                };
                                *counts.entry((a, b)).or_insert(0usize) += 1;
                            }
                        }
                    }
                    OpKind::Barrier | OpKind::Save => {}
                    _ => {
                        for i in 0..op.qubits.len() {
                            for j in (i + 1)..op.qubits.len() {
                                let (a, b) = if op.qubits[i] < op.qubits[j] {
                                    (op.qubits[i], op.qubits[j])
                                } else {
                                    (op.qubits[j], op.qubits[i])
                                };
                                if a < num_qubits && b < num_qubits {
                                    *counts.entry((a, b)).or_insert(0usize) += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let mut edges: Vec<TopoEdge> = counts
        .into_iter()
        .map(|((a, b), w)| TopoEdge { a, b, weight: w })
        .collect();
    edges.sort_by_key(|e| (e.a, e.b));
    edges
}

fn emit_topology(
    svg: &mut String,
    edges: &[TopoEdge],
    num_qubits: usize,
    origin_x: f64,
    origin_y: f64,
    diameter: f64,
) {
    let radius = diameter / 2.0;
    let cx = origin_x + radius;
    let cy = origin_y + radius;
    let node_r = if num_qubits <= 8 {
        radius * 0.14
    } else if num_qubits <= 16 {
        radius * 0.10
    } else {
        radius * 0.06
    };

    let qubit_pos: Vec<(f64, f64)> = (0..num_qubits)
        .map(|i| {
            let angle = -std::f64::consts::FRAC_PI_2
                + 2.0 * std::f64::consts::PI * i as f64 / num_qubits as f64;
            (
                cx + radius * 0.8 * angle.cos(),
                cy + radius * 0.8 * angle.sin(),
            )
        })
        .collect();

    svg.push_str("<g id=\"layer-topology\">\n");

    let title_y = origin_y - 2.0;
    let title_w = 56.0;
    let title_h = 14.0;
    let _ = writeln!(
        svg,
        "<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{title_w}\" height=\"{title_h}\" \
         rx=\"4\" fill=\"var(--bg)\" fill-opacity=\"0.85\" \
         stroke=\"var(--wire)\" stroke-width=\"0.5\" stroke-opacity=\"0.3\"/>",
        cx - title_w / 2.0,
        title_y - title_h * 0.65,
    );
    let _ = writeln!(
        svg,
        "<text x=\"{cx:.1}\" y=\"{title_y:.1}\" text-anchor=\"middle\" \
         class=\"qlabel\" font-size=\"9px\" fill=\"var(--text)\" opacity=\"0.6\">topology</text>",
    );

    let max_w = edges.iter().map(|e| e.weight).max().unwrap_or(1).max(1);
    for edge in edges {
        let (ax, ay) = qubit_pos[edge.a];
        let (bx, by) = qubit_pos[edge.b];
        let t = edge.weight as f64 / max_w as f64;
        let sw = 0.5 + t * 2.5;
        let opacity = 0.25 + t * 0.55;
        let _ = writeln!(
            svg,
            "<line x1=\"{ax:.1}\" y1=\"{ay:.1}\" x2=\"{bx:.1}\" y2=\"{by:.1}\" \
             stroke=\"var(--std-str)\" stroke-width=\"{sw:.1}\" \
             stroke-opacity=\"{opacity:.2}\" stroke-linecap=\"round\"/>",
        );
    }

    for (i, &(px, py)) in qubit_pos.iter().enumerate() {
        let has_edge = edges.iter().any(|e| e.a == i || e.b == i);
        let fill = if has_edge {
            "var(--std-str)"
        } else {
            "var(--wire)"
        };
        let _ = writeln!(
            svg,
            "<circle cx=\"{px:.1}\" cy=\"{py:.1}\" r=\"{node_r:.1}\" \
             fill=\"{fill}\" stroke=\"var(--bg)\" stroke-width=\"1\"/>",
        );
        if num_qubits <= 16 {
            let _ = writeln!(
                svg,
                "<text x=\"{px:.1}\" y=\"{:.1}\" text-anchor=\"middle\" \
                 font-size=\"7px\" fill=\"var(--text)\" \
                 dominant-baseline=\"central\">{i}</text>",
                py + 0.5,
            );
        }
    }

    svg.push_str("</g>\n");
}

const LEGEND_ORDER: [GateCategory; 6] = [
    GateCategory::Standard,
    GateCategory::Parametric,
    GateCategory::Phase,
    GateCategory::Controlled,
    GateCategory::Measure,
    GateCategory::Multi,
];

fn legend_item_width(cat: &GateCategory, font_size: f64) -> f64 {
    let swatch = font_size * 0.9;
    let gap = font_size * 0.33;
    let text_w = cat.display_name().len() as f64 * font_size * CHAR_WIDTH_FACTOR;
    let spacing = font_size * 1.15;
    swatch + gap + text_w + spacing
}

fn emit_legend(
    svg: &mut String,
    opts: &SvgOptions,
    present: &HashSet<GateCategory>,
    circuit_height: f64,
    total_width: f64,
) {
    let avail_w = total_width - opts.padding_left - opts.padding_right;
    let base_font = opts.font_size * 0.92;
    let trailing_base = base_font * 1.15;
    let full_w: f64 = LEGEND_ORDER
        .iter()
        .filter(|c| present.contains(c))
        .map(|c| legend_item_width(c, base_font))
        .sum::<f64>()
        - trailing_base;

    let scale = if full_w > avail_w {
        (avail_w / full_w).max(0.6)
    } else {
        1.0
    };
    let font = base_font * scale;
    let swatch_size = (font * 0.9).max(6.0);
    let swatch_r = 2.0_f64.min(swatch_size * 0.2);
    let gap = font * 0.33;
    let trailing = font * 1.15;

    let total_legend_w: f64 = LEGEND_ORDER
        .iter()
        .filter(|c| present.contains(c))
        .map(|c| legend_item_width(c, font))
        .sum::<f64>()
        - trailing;

    let legend_y = circuit_height + 4.0;
    let start_x = ((total_width - total_legend_w) / 2.0).max(opts.padding_left);

    svg.push_str("<g id=\"layer-legend\">\n");
    let mut x = start_x;
    for cat in &LEGEND_ORDER {
        if !present.contains(cat) {
            continue;
        }
        let prefix = cat.css_prefix();
        let _ = writeln!(
            svg,
            "<rect x=\"{x:.1}\" y=\"{:.1}\" width=\"{swatch_size:.1}\" \
             height=\"{swatch_size:.1}\" rx=\"{swatch_r:.1}\" \
             fill=\"var(--{prefix}-fill)\" stroke=\"var(--{prefix}-str)\" \
             stroke-width=\"0.75\"/>",
            legend_y,
        );
        let _ = writeln!(
            svg,
            "<text x=\"{:.1}\" y=\"{:.1}\" class=\"qlabel\" font-size=\"{font:.1}px\" \
             dominant-baseline=\"central\">{}</text>",
            x + swatch_size + gap,
            legend_y + swatch_size / 2.0,
            cat.display_name(),
        );
        x += legend_item_width(cat, font);
    }
    svg.push_str("</g>\n");
}

fn emit_register_label(
    svg: &mut String,
    register: &str,
    index: usize,
    x: f64,
    y: f64,
    opts: &SvgOptions,
) {
    let _ = writeln!(
        svg,
        "<text x=\"{x:.1}\" y=\"{y:.1}\" text-anchor=\"end\" \
         dominant-baseline=\"central\" class=\"qlabel\" aria-label=\"{register}[{index}]\">\
         <tspan font-style=\"italic\">{register}</tspan>\
         <tspan baseline-shift=\"sub\" font-size=\"{:.1}px\">{index}</tspan></text>",
        opts.font_size * 0.64,
    );
}

#[derive(Clone, Copy)]
struct GateBoxStyle<'a> {
    label: &'a str,
    cat_class: &'a str,
    tip: &'a str,
    mc: &'a str,
}

impl<'a> GateBoxStyle<'a> {
    fn solid(label: &'a str, cat_class: &'a str, tip: &'a str, mc: &'a str) -> Self {
        Self {
            label,
            cat_class,
            tip,
            mc,
        }
    }
}

fn emit_gate_box(svg: &mut String, cx: f64, cy: f64, opts: &SvgOptions, style: GateBoxStyle<'_>) {
    let GateBoxStyle {
        label,
        cat_class,
        tip,
        mc,
    } = style;
    let w = gate_width(label, opts);
    let h = opts.gate_height;
    let _ = writeln!(
        svg,
        "<g class=\"gate {cat_class}{mc}\" aria-label=\"{}\"><title>{tip}</title>\
         <rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\" \
         rx=\"{GATE_CORNER_RADIUS}\" stroke-width=\"1.25\"/>",
        escape_xml(label),
        cx - w / 2.0,
        cy - h / 2.0,
        w,
        h,
    );
    if let Some((name, value)) = parameter_parts(label) {
        let _ = write!(
            svg,
            "<text x=\"{cx:.1}\" y=\"{:.1}\" text-anchor=\"middle\" \
             class=\"gate-name\" font-size=\"{:.1}px\" \
             dominant-baseline=\"central\">{}",
            cy - h * 0.22,
            opts.font_size * 0.9,
            &name[..1],
        );
        if name.len() > 1 {
            let _ = write!(
                svg,
                "<tspan baseline-shift=\"sub\" font-style=\"normal\" \
                 font-size=\"{:.1}px\">{}</tspan>",
                opts.font_size * 0.6,
                &name[1..],
            );
        }
        let _ = writeln!(
            svg,
            "</text><text x=\"{cx:.1}\" y=\"{:.1}\" text-anchor=\"middle\" \
             class=\"gate-param\" font-size=\"{:.1}px\" \
             dominant-baseline=\"central\">{}</text></g>",
            cy + h * 0.27,
            (opts.font_size * 0.6).max(8.0),
            escape_xml(&display_parameter(value)),
        );
    } else {
        let text_w = label.chars().count() as f64 * opts.font_size * CHAR_WIDTH_FACTOR;
        let inner = w - LABEL_PADDING * 0.5;
        let font_attr = if text_w > inner * 0.9 {
            let shrunk = (opts.font_size * inner * 0.9 / text_w).max(8.0);
            format!(" font-size=\"{shrunk:.1}px\"")
        } else {
            String::new()
        };
        let class = if label.chars().count() == 1 {
            "gate-name"
        } else {
            "gate-label"
        };
        let _ = writeln!(
            svg,
            "<text x=\"{cx:.1}\" y=\"{cy:.1}\" text-anchor=\"middle\" \
             class=\"{class}\" dominant-baseline=\"central\"{font_attr}>{}</text></g>",
            escape_xml(label),
        );
    }
}

fn emit_cnot_target(svg: &mut String, cx: f64, cy: f64, opts: &SvgOptions, tip: &str, mc: &str) {
    let r = opts.gate_height * 0.33;
    let _ = writeln!(
        svg,
        "<g class=\"gate gate-ctrl{mc}\"><title>{tip}</title>\
         <circle cx=\"{cx:.1}\" cy=\"{cy:.1}\" r=\"{r:.1}\" stroke-width=\"1.25\"/>\
         <line x1=\"{:.1}\" y1=\"{cy:.1}\" x2=\"{:.1}\" y2=\"{cy:.1}\" \
         stroke-width=\"1.25\"/>\
         <line x1=\"{cx:.1}\" y1=\"{:.1}\" x2=\"{cx:.1}\" y2=\"{:.1}\" \
         stroke-width=\"1.25\"/></g>",
        cx - r,
        cx + r,
        cy - r,
        cy + r,
    );
}

fn emit_swap_cross(svg: &mut String, cx: f64, cy: f64, opts: &SvgOptions, tip: &str, mc: &str) {
    let s = opts.gate_height * 0.16;
    let _ = writeln!(
        svg,
        "<g class=\"gate{mc}\"><title>{tip}</title>\
         <line x1=\"{:.1}\" y1=\"{:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" \
         stroke=\"var(--swap)\" stroke-width=\"1.25\" stroke-linecap=\"round\"/>\
         <line x1=\"{:.1}\" y1=\"{:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" \
         stroke=\"var(--swap)\" stroke-width=\"1.25\" stroke-linecap=\"round\"/></g>",
        cx - s,
        cy - s,
        cx + s,
        cy + s,
        cx - s,
        cy + s,
        cx + s,
        cy - s,
    );
}

fn emit_measure_box(svg: &mut String, cx: f64, cy: f64, opts: &SvgOptions, tip: &str, mc: &str) {
    let w = measure_width(opts);
    let h = opts.gate_height;
    let arc_y = cy + h * 0.14;
    let arc_r = w.min(h) * 0.31;
    let _ = writeln!(
        svg,
        "<g class=\"gate gate-meas{mc}\"><title>{tip}</title>\
         <rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\" \
         rx=\"{GATE_CORNER_RADIUS}\" stroke-width=\"1\"/>\
         <path d=\"M {:.1} {:.1} A {:.1} {:.1} 0 0 1 {:.1} {:.1}\" \
         fill=\"none\" stroke-width=\"1.6\"/>\
         <line x1=\"{cx:.1}\" y1=\"{arc_y:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" \
         stroke-width=\"2\" stroke-linecap=\"round\"/></g>",
        cx - w / 2.0,
        cy - h / 2.0,
        w,
        h,
        cx - arc_r,
        arc_y,
        arc_r,
        arc_r,
        cx + arc_r,
        arc_y,
        cx + arc_r * 0.72,
        arc_y - arc_r * 0.98,
    );
}

fn render_svg_heatmap(moments: &[Vec<PlacedOp>], num_qubits: usize, opts: &SvgOptions) -> String {
    let theme = if opts.dark_mode { &DARK } else { &LIGHT };

    if moments.is_empty() || num_qubits == 0 {
        return empty_svg(theme);
    }

    let depth = moments.len();
    let n = num_qubits;

    const TOOLTIP_LIMIT: usize = 5000;
    let Heatmap {
        row_bucket,
        col_bucket,
        grid,
        max_density,
        details,
    } = Heatmap::new(moments, n, 200, 200, TOOLTIP_LIMIT);
    let actual_cols = grid[0].len();
    let actual_rows = grid.len();
    let aggregated = row_bucket > 1 || col_bucket > 1;
    let use_tooltips = actual_rows * actual_cols < TOOLTIP_LIMIT;
    let binary = max_density == 1;
    let row_totals: Vec<usize> = grid.iter().map(|r| r.iter().sum()).collect();
    let col_totals: Vec<usize> = (0..actual_cols)
        .map(|c| grid.iter().map(|r| r[c]).sum())
        .collect();
    let max_row_total = *row_totals.iter().max().unwrap_or(&1).max(&1);
    let max_col_total = *col_totals.iter().max().unwrap_or(&1).max(&1);

    let cell_w = (640.0 / actual_cols as f64).clamp(4.0, 16.0);
    let cell_h = (320.0 / actual_rows as f64).clamp(4.0, 16.0);
    let row_digits = (n - 1).to_string().len();
    let row_label_chars = if row_bucket > 1 {
        row_digits * 2 + 1
    } else {
        row_digits
    };
    let label_pad = (row_label_chars as f64 * 6.0 + 34.0).max(70.0);
    let top_pad = 64.0;
    let spark_h = 24.0;
    let spark_w = 32.0;
    let mut notes = vec![String::from(
        "One count per wire touched; CX contributes 2.",
    )];
    if aggregated {
        let row_unit = if row_bucket == 1 { "qubit" } else { "qubits" };
        let col_unit = if col_bucket == 1 { "moment" } else { "moments" };
        notes.push(format!(
            "Cells: up to {row_bucket} {row_unit} × {col_bucket} {col_unit}."
        ));
        notes.push(String::from(
            "Counts are sums, not normalized for cell size.",
        ));
        let last_rows = n - (actual_rows - 1) * row_bucket;
        let last_cols = depth - (actual_cols - 1) * col_bucket;
        if last_rows < row_bucket || last_cols < col_bucket {
            let mut partial = Vec::new();
            if last_rows < row_bucket {
                let unit = if last_rows == 1 { "qubit" } else { "qubits" };
                let range = if last_rows == 1 {
                    (n - 1).to_string()
                } else {
                    format!("{}–{}", n - last_rows, n - 1)
                };
                partial.push(format!("final row q[{range}] ({last_rows} {unit})"));
            }
            if last_cols < col_bucket {
                let unit = if last_cols == 1 { "moment" } else { "moments" };
                let range = if last_cols == 1 {
                    (depth - 1).to_string()
                } else {
                    format!("{}–{}", depth - last_cols, depth - 1)
                };
                partial.push(format!("final column m[{range}] ({last_cols} {unit})"));
            }
            notes.push(format!("Partial {}.", partial.join("; ")));
        }
    }
    let bottom_pad = 76.0 + spark_h + (notes.len() - 1) as f64 * 16.0;
    let count_width = max_row_total.to_string().len() as f64 * 6.0 + 10.0;
    let right_pad = 98.0 + spark_w + count_width;

    let grid_w = actual_cols as f64 * cell_w;
    let grid_h = actual_rows as f64 * cell_h;
    let summary = if binary {
        format!("{n} qubits × {depth} moments · active/idle")
    } else {
        format!("{n} qubits × {depth} moments · max cell count {max_density}")
    };
    let mut total_w =
        (label_pad + grid_w + right_pad).max(label_pad + label_width(&summary, 11.0) + 16.0);
    for note in &notes {
        total_w = total_w.max(label_pad + label_width(note, 10.0) + 16.0);
    }
    let total_h = top_pad + grid_h + bottom_pad;

    let mut svg = String::with_capacity(actual_rows * actual_cols * 90 + 4096);

    let _ = writeln!(
        svg,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{total_w:.0}\" height=\"{total_h:.0}\" viewBox=\"0 0 {:.0} {:.0}\" \
         class=\"pq-circuit\" role=\"img\" aria-label=\"Gate activity counts: {n} qubits, {depth} moments\">",
        total_w, total_h,
    );
    emit_theme_vars(&mut svg, theme, opts.auto_theme);
    let _ = writeln!(
        svg,
        ".pq-circuit text{{font-family:Arial,Helvetica,sans-serif;\
         text-rendering:optimizeLegibility;}}\
         .pq-circuit .hm rect{{stroke:var(--bg);stroke-width:0.5;transition:filter 0.1s ease;}}\
         .pq-circuit .hm rect:hover{{stroke:var(--text);stroke-width:1;filter:brightness(1.15);cursor:crosshair;}}",
    );
    if opts.auto_theme {
        let _ = write!(
            svg,
            ".pq-circuit .hm rect,.pq-circuit .hm-key .hm-active{{fill:var(--hm-light);}}\
             .pq-circuit .hm-scale stop{{stop-color:var(--hm-light);}}\
             @media(prefers-color-scheme:dark){{\
             .pq-circuit .hm rect,.pq-circuit .hm-key .hm-active{{fill:var(--hm-dark);}}\
             .pq-circuit .hm-scale stop{{stop-color:var(--hm-dark);}}}}"
        );
    }
    svg.push_str("</style>\n");
    let _ = writeln!(
        svg,
        "<rect width=\"100%\" height=\"100%\" fill=\"var(--bg)\"/>",
    );

    let _ = writeln!(
        svg,
        "<text x=\"{:.0}\" y=\"20\" font-size=\"14\" font-weight=\"600\" \
         fill=\"var(--text)\">Gate activity counts</text>",
        label_pad,
    );
    let _ = writeln!(
        svg,
        "<text x=\"{:.0}\" y=\"36\" font-size=\"11\" fill=\"var(--text)\">\
         {summary}</text>",
        label_pad,
    );

    let cw = cell_w - 1.0;
    let ch = cell_h - 1.0;
    let crisp = cell_w < 6.0;
    let (cell_rx, cell_sr) = if crisp {
        ("0", " shape-rendering=\"crispEdges\"")
    } else {
        ("1", "")
    };
    svg.push_str("<g class=\"hm\">\n");
    for (r, row) in grid.iter().enumerate() {
        for (c, &count) in row.iter().enumerate() {
            if count == 0 {
                continue;
            }
            let ratio = count as f64 / max_density as f64;
            let fill = heatmap_color(ratio, opts.dark_mode && !opts.auto_theme);
            let theme_style = if opts.auto_theme {
                format!(
                    " style=\"--hm-light:{};--hm-dark:{}\"",
                    heatmap_color(ratio, false),
                    heatmap_color(ratio, true),
                )
            } else {
                String::new()
            };
            let x = label_pad + c as f64 * cell_w;
            let y = top_pad + r as f64 * cell_h;
            if use_tooltips {
                let q_lo = r * row_bucket;
                let q_hi = ((r + 1) * row_bucket).min(n) - 1;
                let m_lo = c * col_bucket;
                let m_hi = ((c + 1) * col_bucket).min(depth) - 1;
                let title = match &details {
                    Some(ops) if count == 1 => {
                        let op = ops[r * actual_cols + c].unwrap();
                        format!("Moment {c} · {}", tooltip(op, None))
                    }
                    _ => format!("q[{q_lo}..{q_hi}] m[{m_lo}..{m_hi}]: activity {count}"),
                };
                let _ = writeln!(
                    svg,
                    "<rect x=\"{x:.1}\" y=\"{y:.1}\" width=\"{cw}\" height=\"{ch}\" \
                     rx=\"{cell_rx}\"{cell_sr} fill=\"{fill}\"{theme_style}>\
                     <title>{}</title></rect>",
                    escape_xml(&title),
                );
            } else {
                let _ = writeln!(
                    svg,
                    "<rect x=\"{x:.1}\" y=\"{y:.1}\" width=\"{cw}\" height=\"{ch}\" \
                     rx=\"{cell_rx}\"{cell_sr} fill=\"{fill}\"{theme_style}/>",
                );
            }
        }
    }
    svg.push_str("</g>\n");

    let _ = writeln!(
        svg,
        "<rect x=\"{:.0}\" y=\"{:.0}\" width=\"{:.0}\" height=\"{:.0}\" \
         fill=\"none\" stroke=\"var(--wire)\" stroke-width=\"0.5\" \
         shape-rendering=\"crispEdges\"/>",
        label_pad, top_pad, grid_w, grid_h,
    );

    let label_font = 10.0;
    let tick_spacing_rows = (18.0 / cell_h).ceil() as usize;
    for r in (0..actual_rows).step_by(tick_spacing_rows) {
        let q_start = r * row_bucket;
        let q_end = ((r + 1) * row_bucket).min(n) - 1;
        let label = if q_start == q_end {
            q_start.to_string()
        } else {
            format!("{q_start}–{q_end}")
        };
        let y = top_pad + r as f64 * cell_h + cell_h / 2.0;
        let _ = writeln!(
            svg,
            "<text x=\"{:.0}\" y=\"{y:.1}\" text-anchor=\"end\" \
             font-size=\"{label_font:.0}\" fill=\"var(--text)\" \
             dominant-baseline=\"central\">{label}</text>",
            label_pad - 4.0,
        );
    }

    let col_digits = (depth - 1).to_string().len();
    let col_label_chars = if col_bucket > 1 {
        col_digits * 2 + 1
    } else {
        col_digits
    };
    let tick_spacing_cols =
        ((col_label_chars as f64 * 5.4 + 8.0).max(36.0) / cell_w).ceil() as usize;
    let axis_y = top_pad + grid_h + spark_h + 32.0;
    for c in (0..actual_cols).step_by(tick_spacing_cols) {
        let m = c * col_bucket;
        let m_end = ((c + 1) * col_bucket).min(depth) - 1;
        let label = if m == m_end {
            m.to_string()
        } else {
            format!("{m}–{m_end}")
        };
        let x = label_pad + c as f64 * cell_w;
        let _ = writeln!(
            svg,
            "<text x=\"{x:.1}\" y=\"{axis_y:.0}\" text-anchor=\"middle\" \
             font-size=\"9\" fill=\"var(--text)\">{label}</text>",
        );
    }

    let _ = writeln!(
        svg,
        "<text x=\"{:.0}\" y=\"{:.0}\" text-anchor=\"middle\" \
         font-size=\"10\" fill=\"var(--text)\">moment</text>",
        label_pad + grid_w / 2.0,
        axis_y + 14.0,
    );
    let qx = 18.0;
    let qy = top_pad + grid_h / 2.0;
    let _ = writeln!(
        svg,
        "<text x=\"{qx:.0}\" y=\"{qy:.0}\" text-anchor=\"middle\" \
         font-size=\"10\" fill=\"var(--text)\" transform=\"rotate(-90 {qx:.0} {qy:.0})\">\
         qubit</text>",
    );

    let spark_x = label_pad + grid_w + 4.0;
    let count_spacing_rows = (12.0 / cell_h).ceil() as usize;
    let _ = writeln!(
        svg,
        "<text x=\"{spark_x:.1}\" y=\"{:.1}\" font-size=\"10\" fill=\"var(--text)\">count</text>",
        top_pad - 8.0,
    );
    for (r, &total) in row_totals.iter().enumerate() {
        let bar_w = (total as f64 / max_row_total as f64) * spark_w;
        let y = top_pad + r as f64 * cell_h;
        let q_lo = r * row_bucket;
        let q_hi = ((r + 1) * row_bucket).min(n) - 1;
        let _ = writeln!(
            svg,
            "<rect x=\"{spark_x:.1}\" y=\"{y:.1}\" width=\"{bar_w:.1}\" height=\"{ch:.0}\" \
             rx=\"0.5\" fill=\"var(--wire)\" opacity=\"0.4\">\
             <title>q[{q_lo}..{q_hi}]: activity {total}</title></rect>",
        );
        if r % count_spacing_rows == 0 {
            let _ = writeln!(
                svg,
                "<text x=\"{:.1}\" y=\"{:.1}\" class=\"hm-row-total\" font-size=\"10\" \
                 dominant-baseline=\"central\" fill=\"var(--text)\" \
                 aria-label=\"q[{q_lo}..{q_hi}]: activity {total}\">{total}</text>",
                spark_x + spark_w + 6.0,
                y + cell_h / 2.0,
            );
        }
    }

    let spark_y = top_pad + grid_h + 4.0;
    let _ = writeln!(
        svg,
        "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\" font-size=\"10\" \
         fill=\"var(--text)\">count</text>",
        label_pad - 8.0,
        spark_y + spark_h + 12.0,
    );
    let count_spacing_cols =
        ((max_col_total.to_string().len() as f64 * 6.0 + 3.0) / cell_w).ceil() as usize;
    for (c, &total) in col_totals.iter().enumerate() {
        let bar_h = (total as f64 / max_col_total as f64) * spark_h;
        let x = label_pad + c as f64 * cell_w;
        let y_bar = spark_y + spark_h - bar_h;
        let m_lo = c * col_bucket;
        let m_hi = ((c + 1) * col_bucket).min(depth) - 1;
        let _ = writeln!(
            svg,
            "<rect x=\"{x:.1}\" y=\"{y_bar:.1}\" width=\"{cw:.0}\" height=\"{bar_h:.1}\" \
             rx=\"0.5\" fill=\"var(--wire)\" opacity=\"0.4\">\
             <title>m[{m_lo}..{m_hi}]: activity {total}</title></rect>",
        );
        if c % count_spacing_cols == 0 {
            let _ = writeln!(
                svg,
                "<text x=\"{:.1}\" y=\"{:.1}\" class=\"hm-col-total\" text-anchor=\"middle\" \
                 font-size=\"10\" fill=\"var(--text)\" \
                 aria-label=\"m[{m_lo}..{m_hi}]: activity {total}\">{total}</text>",
                x + cell_w / 2.0,
                spark_y + spark_h + 12.0,
            );
        }
    }

    let legend_x = spark_x + spark_w + count_width + 12.0;
    let legend_y = top_pad;
    if binary {
        let fill = heatmap_color(1.0, opts.dark_mode && !opts.auto_theme);
        let theme_style = if opts.auto_theme {
            format!(
                " style=\"--hm-light:{};--hm-dark:{}\"",
                heatmap_color(1.0, false),
                heatmap_color(1.0, true),
            )
        } else {
            String::new()
        };
        let _ = writeln!(
            svg,
            "<g class=\"hm-key\" aria-label=\"Cell activity\">\
             <rect x=\"{legend_x:.1}\" y=\"{legend_y:.1}\" width=\"10\" height=\"10\" \
             class=\"hm-active\" fill=\"{fill}\"{theme_style}/>\
             <text x=\"{:.1}\" y=\"{:.1}\" font-size=\"11\" fill=\"var(--text)\">Active</text>\
             <rect x=\"{legend_x:.1}\" y=\"{:.1}\" width=\"10\" height=\"10\" \
             fill=\"var(--bg)\" stroke=\"var(--wire)\" stroke-width=\"0.5\"/>\
             <text x=\"{:.1}\" y=\"{:.1}\" font-size=\"11\" fill=\"var(--text)\">Idle</text></g>",
            legend_x + 16.0,
            legend_y + 9.0,
            legend_y + 22.0,
            legend_x + 16.0,
            legend_y + 31.0,
        );
    } else {
        let legend_h = grid_h.clamp(64.0, 120.0);
        let legend_w = 14.0;
        let legend_id = "hm-legend";
        let _ = write!(
            svg,
            "<defs><linearGradient id=\"{legend_id}\" class=\"hm-scale\" x1=\"0\" y1=\"0\" x2=\"0\" y2=\"1\">"
        );
        for i in 0..5 {
            let offset = i as f64 / 4.0 * 100.0;
            let ratio = 1.0 - i as f64 / 4.0;
            let fill = heatmap_color(ratio, opts.dark_mode && !opts.auto_theme);
            let theme_style = if opts.auto_theme {
                format!(
                    " style=\"--hm-light:{};--hm-dark:{}\"",
                    heatmap_color(ratio, false),
                    heatmap_color(ratio, true),
                )
            } else {
                String::new()
            };
            let _ = write!(
                svg,
                "<stop offset=\"{offset:.0}%\" stop-color=\"{fill}\"{theme_style}/>"
            );
        }
        let _ = writeln!(svg, "</linearGradient></defs>");
        let _ = writeln!(
            svg,
            "<rect x=\"{legend_x:.0}\" y=\"{legend_y:.0}\" width=\"{legend_w}\" \
         height=\"{legend_h:.0}\" rx=\"2\" fill=\"url(#{legend_id})\" \
         stroke=\"var(--wire)\" stroke-width=\"0.5\"/>",
        );
        let _ = writeln!(
            svg,
            "<text x=\"{:.0}\" y=\"{:.1}\" font-size=\"9\" fill=\"var(--text)\">{max_density}</text>",
            legend_x + legend_w + 4.0,
            legend_y + 6.0,
        );
        let mid_val = if max_density % 2 == 0 {
            (max_density / 2).to_string()
        } else {
            format!("{:.1}", max_density as f64 / 2.0)
        };
        let _ = writeln!(
            svg,
            "<text x=\"{:.0}\" y=\"{:.1}\" font-size=\"9\" fill=\"var(--text)\">{mid_val}</text>",
            legend_x + legend_w + 4.0,
            legend_y + legend_h / 2.0 + 3.0,
        );
        let _ = writeln!(
            svg,
            "<text x=\"{:.0}\" y=\"{:.1}\" font-size=\"9\" fill=\"var(--text)\">0</text>",
            legend_x + legend_w + 4.0,
            legend_y + legend_h,
        );
    }

    for (i, note) in notes.iter().enumerate() {
        let _ = writeln!(
            svg,
            "<text x=\"{label_pad:.1}\" y=\"{:.1}\" class=\"hm-note\" font-size=\"10\" \
             fill=\"var(--text)\">{}</text>",
            axis_y + 36.0 + i as f64 * 16.0,
            escape_xml(note),
        );
    }

    svg.push_str("</svg>\n");
    svg
}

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
#[path = "svg_tests.rs"]
mod tests;
