//! Gate-density heatmap SVG rendering.

use std::fmt::Write;

use super::super::layout::{Heatmap, PlacedOp};
use super::*;

pub(super) fn render_svg_heatmap(
    moments: &[Vec<PlacedOp>],
    num_qubits: usize,
    opts: &SvgOptions,
) -> String {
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
