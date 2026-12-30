//! SVG options, color themes, gate categorization, and label helpers.

use std::borrow::Cow;
use std::fmt::Write;

use super::super::layout::{OpKind, PlacedOp};
use super::*;
use crate::gates::Gate;

pub(super) const GATE_CORNER_RADIUS: f64 = 0.0;
pub(super) const LABEL_GAP: f64 = 8.0;
pub(super) const CHAR_WIDTH_FACTOR: f64 = 0.62;
pub(super) const LABEL_PADDING: f64 = 16.0;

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

pub(super) struct GateStyle {
    pub(super) fill: &'static str,
    pub(super) stroke: &'static str,
    pub(super) text: &'static str,
}

pub(super) struct Theme {
    pub(super) bg: &'static str,
    pub(super) wire: &'static str,
    pub(super) text: &'static str,
    pub(super) control_dot: &'static str,
    pub(super) control_border: &'static str,
    pub(super) swap_stroke: &'static str,
    pub(super) barrier: &'static str,
    pub(super) standard: GateStyle,
    pub(super) parametric: GateStyle,
    pub(super) phase: GateStyle,
    pub(super) controlled: GateStyle,
    pub(super) measure: GateStyle,
    pub(super) multi: GateStyle,
}

pub(super) const LIGHT: Theme = Theme {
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

pub(super) const DARK: Theme = Theme {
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
pub(super) enum GateCategory {
    Standard,
    Parametric,
    Phase,
    Controlled,
    Measure,
    Multi,
}

impl GateCategory {
    pub(super) fn css_class(&self) -> &'static str {
        match self {
            Self::Standard => "gate-std",
            Self::Parametric => "gate-par",
            Self::Phase => "gate-pha",
            Self::Controlled => "gate-ctrl",
            Self::Measure => "gate-meas",
            Self::Multi => "gate-mfus",
        }
    }

    pub(super) fn display_name(&self) -> &'static str {
        match self {
            Self::Standard => "Standard",
            Self::Parametric => "Parametric",
            Self::Phase => "Phase",
            Self::Controlled => "Controlled",
            Self::Measure => "Measure",
            Self::Multi => "Fused",
        }
    }

    pub(super) fn css_prefix(&self) -> &'static str {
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
    pub(super) fn emit_css_vars(&self, svg: &mut String) {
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

pub(super) fn classify_gate(gate: Option<&Gate>) -> GateCategory {
    match gate {
        Some(Gate::S | Gate::T | Gate::Sdg | Gate::Tdg | Gate::P(_)) => GateCategory::Phase,
        Some(Gate::Rx(_) | Gate::Ry(_) | Gate::Rz(_) | Gate::Rzz(_)) => GateCategory::Parametric,
        _ => GateCategory::Standard,
    }
}

pub(super) fn heatmap_stops(dark_mode: bool) -> [(f64, f64, f64); 5] {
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

pub(super) fn heatmap_color(t: f64, dark_mode: bool) -> String {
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

pub(super) fn escape_xml(s: &str) -> std::borrow::Cow<'_, str> {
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

pub(super) fn label_width(label: &str, font_size: f64) -> f64 {
    label.chars().count() as f64 * font_size * CHAR_WIDTH_FACTOR + LABEL_PADDING
}

pub(super) fn parameter_parts(label: &str) -> Option<(&str, &str)> {
    let (name, value) = label.split_once('(')?;
    if !matches!(name, "Rx" | "Ry" | "Rz" | "Rzz" | "P") {
        return None;
    }
    Some((name, value.strip_suffix(')')?))
}

pub(super) fn display_parameter(value: &str) -> Cow<'_, str> {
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

pub(super) fn gate_label(op: &PlacedOp) -> Cow<'_, str> {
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

pub(super) fn gate_width(label: &str, opts: &SvgOptions) -> f64 {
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

pub(super) fn category(op: &PlacedOp) -> GateCategory {
    match op.kind {
        OpKind::MultiFused => GateCategory::Multi,
        OpKind::Measure { .. } | OpKind::Reset => GateCategory::Measure,
        OpKind::Controlled { .. } => controlled_category(op),
        _ => classify_gate(op.gate.as_ref()),
    }
}

pub(super) fn controlled_category(op: &PlacedOp) -> GateCategory {
    if op.gate.as_ref().and_then(Gate::controlled_phase).is_some() {
        GateCategory::Phase
    } else {
        GateCategory::Controlled
    }
}

pub(super) fn controlled_target_label(op: &PlacedOp) -> Cow<'_, str> {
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

pub(super) fn emit_theme_vars(svg: &mut String, theme: &Theme, auto_theme: bool) {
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

pub(super) fn empty_svg(theme: &Theme) -> String {
    format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"200\" height=\"60\" viewBox=\"0 0 200 60\">\
         <rect width=\"100%\" height=\"100%\" fill=\"{}\"/>\
         <text x=\"100\" y=\"35\" text-anchor=\"middle\" \
         font-family=\"monospace\" font-size=\"14\" fill=\"{}\">empty circuit</text>\
         </svg>",
        theme.bg, theme.text,
    )
}

pub(super) fn tooltip(op: &PlacedOp, label: Option<&feedback::Label>) -> String {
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
        OpKind::Conditional(guard) => {
            format!(
                "{} on {} {}",
                gate_label(op),
                qs.join(", "),
                label.map_or_else(
                    || Cow::Owned(feedback::predicate(&guard.condition)),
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
