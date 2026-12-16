use std::borrow::Cow;
use std::fmt::Write;

use super::{
    PlacedOp, SvgLayout, SvgOptions, display_parameter, escape_xml, gate_label, label_width,
    parameter_parts,
};
use crate::circuit::ClassicalCondition;

pub(super) fn predicate(condition: &ClassicalCondition) -> String {
    use ClassicalCondition::*;
    match condition {
        BitIsOne(bit) => format!("if c[{bit}] = 1"),
        BitIsZero(bit) => format!("if c[{bit}] = 0"),
        RegisterEquals {
            offset,
            size,
            value,
        } => format!("if c[{offset}..{}] = {value}", offset + size),
        RegisterNotEquals {
            offset,
            size,
            value,
        } => format!("if c[{offset}..{}] ≠ {value}", offset + size),
        Parity { bits, expected } => {
            let mut label = String::from("if ");
            if bits.is_empty() {
                label.push('0');
            }
            for (i, bit) in bits.iter().enumerate() {
                if i > 0 {
                    label.push_str(" ⊕ ");
                }
                let _ = write!(label, "c[{bit}]");
            }
            let _ = write!(label, " = {}", u8::from(*expected));
            label
        }
    }
}

fn gate_name(label: &str) -> Cow<'_, str> {
    if let Some((name, value)) = parameter_parts(label) {
        Cow::Owned(format!("{name}({})", display_parameter(value)))
    } else {
        Cow::Borrowed(label)
    }
}

pub(super) struct Label {
    pub(super) predicate: String,
    pub(super) width: f64,
    name: String,
}

impl Label {
    pub(super) fn new(op: &PlacedOp, condition: &ClassicalCondition, opts: &SvgOptions) -> Self {
        let name = gate_name(&gate_label(op)).into_owned();
        let predicate = predicate(condition);
        let width = label_width(&predicate, (opts.font_size * 0.62).max(8.0))
            .max(label_width(&name, opts.font_size))
            .max(opts.gate_min_width);
        Self {
            name,
            predicate,
            width,
        }
    }
}

pub(super) fn emit(
    svg: &mut String,
    layout: &SvgLayout,
    opts: &SvgOptions,
    placed: &super::PositionedOp<'_>,
    condition: &ClassicalCondition,
    tip: &str,
    mc: &str,
) {
    let x = placed.x;
    let op = placed.op;
    let label = placed.condition.as_ref().unwrap();
    let (first, bottom) = layout.wires.span(op).unwrap();
    let mut last = None;
    condition.for_each_bit(|bit| {
        last = Some(bit.max(last.unwrap_or(0)));
    });
    let top = layout.wire_y(first, opts);
    let end = match last {
        Some(bit) => layout.classical_y(bit, opts),
        None => layout.wire_y(bottom, opts),
    };
    let _ = writeln!(
        svg,
        "<path class=\"condition-read\" d=\"M{x:.1} {top:.1} V{end:.1}\" \
         stroke=\"var(--text)\" stroke-width=\"1.3\" stroke-dasharray=\"4 3\"/>"
    );
    condition.for_each_bit(|bit| {
        let _ = writeln!(
            svg,
            "<rect class=\"condition-bit\" x=\"{:.1}\" y=\"{:.1}\" width=\"7\" height=\"7\" \
             fill=\"var(--text)\" stroke=\"var(--bg)\" aria-label=\"Read c[{bit}]\"/>",
            x - 3.5,
            layout.classical_y(bit, opts) - 3.5,
        );
    });

    let cat_class = super::category(op).css_class();
    let w = label.width;
    let name = escape_xml(&label.name);
    let test = escape_xml(&label.predicate);
    let h = opts.gate_height;
    let left = x - w / 2.0;
    for row in layout.wires.rows(op) {
        let y = layout.wire_y(row, opts);
        let _ = writeln!(
            svg,
            "<g class=\"gate {cat_class}{mc}\" aria-label=\"{tip}\"><title>{tip}</title>\
             <rect x=\"{left:.1}\" y=\"{:.1}\" width=\"{w:.1}\" height=\"{h:.1}\" stroke-width=\"1.25\"/>\
             <rect class=\"predicate-band\" x=\"{left:.1}\" y=\"{:.1}\" width=\"{w:.1}\" height=\"{:.1}\"/>\
             <text x=\"{x:.1}\" y=\"{:.1}\" class=\"gate-name\" text-anchor=\"middle\" \
             dominant-baseline=\"central\" font-size=\"{:.1}\">{}</text>\
             <text x=\"{x:.1}\" y=\"{:.1}\" class=\"predicate\" text-anchor=\"middle\" \
             dominant-baseline=\"central\" font-size=\"{:.1}\">{}</text></g>",
            y - h * 0.5,
            y + h * 0.06,
            h * 0.44,
            y - h * 0.22,
            opts.font_size * 0.88,
            name,
            y + h * 0.28,
            (opts.font_size * 0.62).max(8.0),
            test,
        );
    }
}
