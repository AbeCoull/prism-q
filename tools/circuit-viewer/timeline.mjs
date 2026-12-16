import { n, depth, ordinal, pairs, isPair, rowAt } from "./circuit.mjs";
import { top, left, right, clamp } from "./viewport.mjs";
export function createTimeline({ ctx, view, palette, box, line, label, clip, mono }) {
  const { width, plot } = view;
  function makeCanvas(w, h) {
    const cv = document.createElement("canvas");
    cv.width = w;
    cv.height = h;
    return cv;
  }
  let summary;
  const tiles = new Map();
  function makeSummary() {
    summary = makeCanvas(plot * 2, 100);
    const g = summary.getContext("2d");
    const bins = Math.floor(plot / 2);
    for (let i = 0; i < bins; i++) {
      const a = Math.floor((i * depth) / bins),
        b = Math.floor(((i + 1) * depth) / bins);
      const count = ordinal[b] - ordinal[a];
      let pair = 0;
      for (let t = a; t < b; t++) pair += pairs[t];
      const unit = 100 / n / (b - a);
      const x = Math.round((i * summary.width) / bins),
        w = Math.round(((i + 1) * summary.width) / bins) - x;
      g.fillStyle = palette.single;
      g.fillRect(x, 100 - count * unit, w, (count - pair) * unit);
      g.fillStyle = palette.focus;
      g.fillRect(x, 100 - pair * unit, w, pair * unit);
    }
  }
  function tile(t, bin) {
    const key = bin * depth + t;
    if (tiles.has(key)) return tiles.get(key);
    const cols = Math.min(256, Math.ceil((depth - t) / bin)),
      cv = makeCanvas(cols, n);
    const c = cv.getContext("2d"),
      img = c.createImageData(cols, n);
    const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
    const bg = rgb(palette.bg),
      single = rgb(palette.single),
      pair = rgb(palette.focus);
    const rows = [];
    for (let x = 0; x < cols; x++) {
      const a = t + x * bin,
        b = Math.min(depth, a + bin);
      for (let j = a; j < b; j++) rows[j - a] = rowAt(j);
      for (let q = 0; q < n; q++) {
        let u = 0,
          v = 0;
        for (let j = 0; j < b - a; j++) {
          const code = rows[j][q];
          if (code !== ".") {
            if (code === "+" || isPair(code)) v++;
            else u++;
          }
        }
        const k = (q * cols + x) * 4;
        for (let ch = 0; ch < 3; ch++)
          img.data[k + ch] = ((b - a - u - v) * bg[ch] + u * single[ch] + v * pair[ch]) / (b - a);
        img.data[k + 3] = 255;
      }
    }
    c.putImageData(img, 0, 0);
    if (tiles.size >= 48) tiles.delete(tiles.keys().next().value);
    tiles.set(key, cv);
    return cv;
  }
  function heat(from, span, q, rows, y, h) {
    const bin = 2 ** Math.max(0, Math.floor(Math.log2(span / plot)));
    const stride = bin * 256,
      dx = plot / span,
      dy = h / rows;
    clip(left, y, plot, h);
    ctx.imageSmoothingEnabled = dx < 1.25 && dy < 1.5;
    for (
      let t = Math.max(0, Math.floor(from / stride) * stride);
      t < Math.min(depth, from + span);
      t += stride
    ) {
      const cv = tile(t, bin);
      const x = left + (t - from) * dx;
      ctx.drawImage(cv, x, y - q * dy, cv.width * bin * dx + 0.15, n * dy);
    }
    ctx.restore();
  }

  function ticks(from, span, y, current = null) {
    const dx = plot / span;
    const stride = 2 ** Math.max(0, Math.ceil(Math.log2(46 / dx)));
    const first = Math.max(0, Math.ceil((from - 0.5) / stride) * stride);
    let last = -100;
    for (let t = first; t < Math.min(depth, from + span); t += stride) {
      const x = left + (t + 0.5 - from) * dx;
      const on = current?.t === t;
      if (x > width - 19) continue;
      label(t, x, y, on ? palette.marker : palette.quiet, 11.6, on ? 700 : 400);
      last = x;
    }
    if (!current && left + plot - last > 68)
      label(
        Math.min(depth - 1, Math.ceil(from + span) - 1),
        width - right,
        y,
        palette.quiet,
        11.6,
        400,
        mono,
        "right",
      );
  }
  function overview(m, chosen) {
    ticks(0, depth, 11);
    for (const a of [0, 64, 128])
      label(a, left - 8, 73 - (50 * a) / 128, palette.quiet, 11.1, 400, mono, "right");
    ctx.drawImage(summary, left, 23, plot, 50);
    line(left, 73.5, left + plot, 73.5, palette.line);
    const z = m.show * m.local + (1 - m.show) * m.span;
    const start = m.show * m.start + (1 - m.show) * m.x0;
    const w = Math.max(4, (z * plot) / depth),
      x = clamp(left + (start * plot) / depth, left, width - right - w);
    box(x, 21, w, 54, null, palette.bg, 4);
    box(x, 21, w, 54, null, palette.marker, 1.45);
    const mx = left + (plot * chosen.momentCenter) / depth;
    box(mx - 1.5, 77, 3, 4, palette.marker);
    line(11, top - 0.5, width - 11, top - 0.5, palette.line);
    if (m.show > 0) {
      ctx.save();
      ctx.globalAlpha = m.show;
      const h = m.localHeight,
        y = m.localTop;
      ticks(m.start, m.local, top + 10);
      heat(m.start, m.local, 0, n, y, h);
      box(left, y, plot, h, palette.scrim);
      for (const q of [0, 32, 64, 96, 127]) {
        if (h > 80)
          label(
            "q" + q,
            left - 8,
            y + clamp(((q + 0.5) * h) / n, 4, h - 4),
            palette.quiet,
            11.1,
            400,
            mono,
            "right",
          );
      }
      const w = Math.max(5, (m.span * plot) / m.local),
        hh = Math.max(5, (m.rows * h) / n);
      const x = clamp(left + ((m.x0 - m.start) * plot) / m.local, left, width - right - w);
      const yy = clamp(y + (m.q0 * h) / n, y, y + h - hh);
      box(x, yy, w, hh, null, palette.bg, 4.7);
      box(x, yy, w, hh, null, palette.marker, 1.75);
      box(x, y - 4, w, 2, palette.marker);
      box(left - 5, yy, 2, hh, palette.marker);
      line(11, m.y0 - 27.5, width - 11, m.y0 - 27.5, palette.line);
      ctx.restore();
    }
  }

  makeSummary();
  return { overview, heat, ticks };
}
