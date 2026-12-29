//! Horizontal bar chart of a counts histogram for Jupyter rich display.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::fmt::Write;

/// Bars drawn before the remaining outcomes fold into one `other` bar.
pub(super) const TOP_OUTCOMES: usize = 16;

const MAX_LABEL_CHARS: usize = 24;
const CHAR_WIDTH: f64 = 7.4;
const ROW_HEIGHT: f64 = 22.0;
const BAR_HEIGHT: f64 = 15.0;
const BAR_AREA_WIDTH: f64 = 280.0;
const PAD: f64 = 14.0;
const HEADER_HEIGHT: f64 = 26.0;

/// Light and dark values are the circuit diagram's (`Circuit._repr_svg_`), so a
/// histogram sits next to its circuit in the same palette.
const STYLE: &str = "<style>\
.pq-counts{--bg:#faf7ec;--text:#1e252d;--wire:#797b72;\
--bar-fill:#d9e6fa;--bar-str:#214f9c;--other-fill:#e2dfd5;--other-str:#5b544b;}\
@media(prefers-color-scheme:dark){.pq-counts{--bg:#181e26;--text:#f6efdc;--wire:#88919a;\
--bar-fill:#233c68;--bar-str:#93baff;--other-fill:#3d4146;--other-str:#b8b3a8;}}\
.pq-counts text{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;\
font-size:12px;fill:var(--text);font-variant-numeric:tabular-nums;}\
.pq-counts .summary{font-family:Arial,Helvetica,sans-serif;}\
.pq-counts .bar rect{fill:var(--bar-fill);stroke:var(--bar-str);stroke-width:1;}\
.pq-counts .other rect{fill:var(--other-fill);stroke:var(--other-str);stroke-width:1;}\
.pq-counts .axis{stroke:var(--wire);stroke-width:1;}\
</style>";

fn bitstring(key: &[u64], num_bits: usize) -> String {
    (0..num_bits)
        .map(|i| {
            let word = key.get(i / 64).copied().unwrap_or(0);
            if (word >> (i % 64)) & 1 == 1 {
                '1'
            } else {
                '0'
            }
        })
        .collect()
}

/// Orders keys as their bitstrings sort, bit 0 being the leftmost character.
fn bitstring_order(a: &[u64], b: &[u64]) -> Ordering {
    let words = a.len().max(b.len());
    (0..words)
        .map(|i| {
            let x = a.get(i).copied().unwrap_or(0).reverse_bits();
            let y = b.get(i).copied().unwrap_or(0).reverse_bits();
            x.cmp(&y)
        })
        .find(|o| o.is_ne())
        .unwrap_or(Ordering::Equal)
}

fn shorten(label: &str) -> String {
    let len = label.chars().count();
    if len <= MAX_LABEL_CHARS {
        return label.to_owned();
    }
    let keep = (MAX_LABEL_CHARS - 1) / 2;
    let head: String = label.chars().take(keep).collect();
    let tail: String = label.chars().skip(len - keep).collect();
    format!("{head}…{tail}")
}

struct Bar {
    label: String,
    title: String,
    count: u64,
    other: bool,
}

/// Top [`TOP_OUTCOMES`] bitstrings by count, ties in bitstring order, with any
/// remaining outcomes summed into a trailing `other` bar.
fn bars(counts: &HashMap<Vec<u64>, u64>, num_bits: usize) -> Vec<Bar> {
    let mut entries: Vec<(&Vec<u64>, u64)> = counts.iter().map(|(k, &c)| (k, c)).collect();
    entries.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| bitstring_order(a.0, b.0)));
    let mut bars: Vec<Bar> = entries
        .iter()
        .take(TOP_OUTCOMES)
        .map(|(key, count)| {
            let bits = bitstring(key, num_bits);
            Bar {
                label: shorten(&bits),
                title: bits,
                count: *count,
                other: false,
            }
        })
        .collect();
    let rest = &entries[entries.len().min(TOP_OUTCOMES)..];
    if !rest.is_empty() {
        let count = rest.iter().map(|(_, c)| c).sum();
        bars.push(Bar {
            label: "other".to_owned(),
            title: format!("{} more outcomes", rest.len()),
            count,
            other: true,
        });
    }
    bars
}

pub(super) fn counts_svg(counts: &HashMap<Vec<u64>, u64>, num_bits: usize) -> String {
    let bars = bars(counts, num_bits);
    let total: u64 = counts.values().sum();
    let max = bars.iter().map(|b| b.count).max().unwrap_or(0);

    let label_chars = bars
        .iter()
        .map(|b| b.label.chars().count())
        .max()
        .unwrap_or(0)
        .max(5);
    let label_width = label_chars as f64 * CHAR_WIDTH;
    let count_chars = max.to_string().len() + " (100.0%)".len();
    let bar_x = PAD + label_width + 8.0;
    let width = bar_x + BAR_AREA_WIDTH + 8.0 + count_chars as f64 * CHAR_WIDTH + PAD;
    let rows = bars.len().max(1) as f64;
    let height = HEADER_HEIGHT + rows * ROW_HEIGHT + PAD;

    let mut svg = String::with_capacity(1024 + bars.len() * 320);
    let _ = write!(
        svg,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width:.0}\" height=\"{height:.0}\" \
         viewBox=\"0 0 {width:.0} {height:.0}\" class=\"pq-counts\" role=\"img\" \
         aria-label=\"Counts histogram: {total} shots, {} outcomes\">",
        counts.len(),
    );
    svg.push_str(STYLE);
    svg.push_str("<rect width=\"100%\" height=\"100%\" fill=\"var(--bg)\"/>");
    let summary = if total == 0 {
        "no shots".to_owned()
    } else {
        format!(
            "{total} shots · {} outcome{} · {num_bits} classical bit{}",
            counts.len(),
            if counts.len() == 1 { "" } else { "s" },
            if num_bits == 1 { "" } else { "s" },
        )
    };
    let _ = write!(
        svg,
        "<text class=\"summary\" x=\"{PAD:.0}\" y=\"18\">{summary}</text>"
    );

    let top = HEADER_HEIGHT;
    let _ = write!(
        svg,
        "<line class=\"axis\" x1=\"{bar_x:.1}\" y1=\"{top:.1}\" x2=\"{bar_x:.1}\" y2=\"{:.1}\"/>",
        top + rows * ROW_HEIGHT,
    );
    for (row, bar) in bars.iter().enumerate() {
        let y = top + row as f64 * ROW_HEIGHT;
        let mid = y + ROW_HEIGHT / 2.0;
        let w = if max == 0 {
            0.0
        } else {
            (bar.count as f64 / max as f64 * BAR_AREA_WIDTH).max(1.0)
        };
        let share = if total == 0 {
            0.0
        } else {
            bar.count as f64 / total as f64 * 100.0
        };
        let class = if bar.other { "other" } else { "bar" };
        let _ = write!(
            svg,
            "<g class=\"{class}\"><title>{}: {} ({share:.1}%)</title>\
             <text x=\"{:.1}\" y=\"{mid:.1}\" text-anchor=\"end\" dominant-baseline=\"central\">{}</text>\
             <rect x=\"{bar_x:.1}\" y=\"{:.1}\" width=\"{w:.1}\" height=\"{BAR_HEIGHT:.1}\"/>\
             <text x=\"{:.1}\" y=\"{mid:.1}\" dominant-baseline=\"central\">{} ({share:.1}%)</text></g>",
            bar.title,
            bar.count,
            bar_x - 8.0,
            bar.label,
            mid - BAR_HEIGHT / 2.0,
            bar_x + w + 6.0,
            bar.count,
        );
    }
    svg.push_str("</svg>");
    svg
}

#[cfg(test)]
mod tests {
    use super::*;

    fn histogram(entries: &[(u64, u64)]) -> HashMap<Vec<u64>, u64> {
        entries.iter().map(|&(k, c)| (vec![k], c)).collect()
    }

    #[test]
    fn bitstring_puts_bit_zero_first() {
        assert_eq!(bitstring(&[0b001], 3), "100");
        assert_eq!(
            bitstring(&[0, 1], 66),
            format!("{}1{}", "0".repeat(64), "0")
        );
    }

    #[test]
    fn bars_sort_by_count_then_bitstring() {
        let counts = histogram(&[(0b00, 5), (0b01, 9), (0b10, 5)]);
        let labels: Vec<String> = bars(&counts, 2).into_iter().map(|b| b.label).collect();
        assert_eq!(labels, ["10", "00", "01"]);
    }

    #[test]
    fn outcomes_past_the_top_fold_into_other() {
        let entries: Vec<(u64, u64)> = (0..20).map(|k| (k, 100 - k)).collect();
        let bars = bars(&histogram(&entries), 5);
        assert_eq!(bars.len(), TOP_OUTCOMES + 1);
        let other = bars.last().unwrap();
        assert!(other.other);
        assert_eq!(other.label, "other");
        assert_eq!(other.count, (16..20).map(|k| 100 - k).sum::<u64>());
    }

    #[test]
    fn wide_labels_are_shortened() {
        let label = shorten(&"01".repeat(40));
        assert_eq!(label.chars().count(), MAX_LABEL_CHARS - 1);
        assert!(label.contains('…'));
    }

    #[test]
    fn empty_histogram_still_renders() {
        let svg = counts_svg(&HashMap::new(), 2);
        assert!(svg.starts_with("<svg") && svg.ends_with("</svg>"));
        assert!(svg.contains("no shots"));
    }
}
