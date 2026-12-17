//! SVG element emission for wires, gates, topology, and legends.

use std::collections::{HashMap, HashSet};
use std::fmt::Write;

use super::super::layout::{OpKind, PlacedOp};
use super::*;

/// Write the root element, marker defs, stylesheet, background layer and stats line.
pub(super) fn emit_header_defs(svg: &mut String, l: &SvgLayout, theme: &Theme, opts: &SvgOptions) {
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
pub(super) fn emit_wires(svg: &mut String, l: &SvgLayout, opts: &SvgOptions) {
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
pub(super) fn emit_classical(svg: &mut String, l: &SvgLayout, opts: &SvgOptions) {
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

pub(super) fn emit_moment_ops(svg: &mut String, l: &SvgLayout, opts: &SvgOptions) {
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

pub(super) fn render_svg(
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

pub(super) struct TopoEdge {
    pub(super) a: usize,
    pub(super) b: usize,
    pub(super) weight: usize,
}

pub(super) fn extract_topology(moments: &[Vec<PlacedOp>], num_qubits: usize) -> Vec<TopoEdge> {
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

pub(super) fn emit_topology(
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

pub(super) const LEGEND_ORDER: [GateCategory; 6] = [
    GateCategory::Standard,
    GateCategory::Parametric,
    GateCategory::Phase,
    GateCategory::Controlled,
    GateCategory::Measure,
    GateCategory::Multi,
];

pub(super) fn legend_item_width(cat: &GateCategory, font_size: f64) -> f64 {
    let swatch = font_size * 0.9;
    let gap = font_size * 0.33;
    let text_w = cat.display_name().len() as f64 * font_size * CHAR_WIDTH_FACTOR;
    let spacing = font_size * 1.15;
    swatch + gap + text_w + spacing
}

pub(super) fn emit_legend(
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

pub(super) fn emit_register_label(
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
pub(super) struct GateBoxStyle<'a> {
    pub(super) label: &'a str,
    pub(super) cat_class: &'a str,
    pub(super) tip: &'a str,
    pub(super) mc: &'a str,
}

impl<'a> GateBoxStyle<'a> {
    pub(super) fn solid(label: &'a str, cat_class: &'a str, tip: &'a str, mc: &'a str) -> Self {
        Self {
            label,
            cat_class,
            tip,
            mc,
        }
    }
}

pub(super) fn emit_gate_box(
    svg: &mut String,
    cx: f64,
    cy: f64,
    opts: &SvgOptions,
    style: GateBoxStyle<'_>,
) {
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

pub(super) fn emit_cnot_target(
    svg: &mut String,
    cx: f64,
    cy: f64,
    opts: &SvgOptions,
    tip: &str,
    mc: &str,
) {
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

pub(super) fn emit_swap_cross(
    svg: &mut String,
    cx: f64,
    cy: f64,
    opts: &SvgOptions,
    tip: &str,
    mc: &str,
) {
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

pub(super) fn emit_measure_box(
    svg: &mut String,
    cx: f64,
    cy: f64,
    opts: &SvgOptions,
    tip: &str,
    mc: &str,
) {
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
