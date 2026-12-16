import { n, angle, isPair, rowAt } from "./circuit.mjs";
import { canvasHeight, left, right, clamp } from "./viewport.mjs";
import { createTimeline } from "./timeline.mjs";
function blend(a, b, amount) {
  return (
    "#" +
    [1, 3, 5]
      .map((i) => {
        const x = parseInt(a.slice(i, i + 2), 16),
          y = parseInt(b.slice(i, i + 2), 16);
        return Math.round(x + (y - x) * amount)
          .toString(16)
          .padStart(2, "0");
      })
      .join("")
  );
}
function theme(light) {
  const bg = light ? "#faf9f5" : "#1b1b19",
    ink = light ? "#23221f" : "#f4f3ed";
  const plate = light
    ? { focus: "#454f16", washed: "#e8edc7", signal: "#485600", select: "#f0f3cf" }
    : { focus: "#c3cc84", washed: "#303420", signal: "#def34f", select: "#31351a" };
  const colors = {
    bg,
    ink,
    ...plate,
    quiet: blend(bg, ink, 0.76),
    wire: blend(bg, ink, light ? 0.56 : 0.45),
    line: blend(bg, ink, 0.18),
    gate: blend(bg, ink, 0.65),
    face: blend(bg, ink, light ? 0.025 : 0.065),
  };
  colors.single = blend(bg, ink, light ? 0.25 : 0.26);
  colors.multi = plate.focus;
  colors.rotation = light ? "#404332" : "#d6d8c9";
  colors.rotationEdge = light ? "#70765d" : "#959b83";
  colors.rotationFace = light ? "#eff0e6" : "#2c2e27";
  colors.marker = light ? "#525936" : "#c8cfaa";
  colors.outline = blend(plate.select, plate.signal, 0.73);
  colors.scrim = light ? "rgba(250,249,245,.22)" : "rgba(27,27,25,.22)";
  return colors;
}

const sans = "'Segoe UI Variable Text', 'Segoe UI', Helvetica, Arial, sans-serif",
  mono = "Consolas, 'Liberation Mono', monospace";

export function createRenderer(stage, view, dark) {
  const { width, plot } = view,
    ctx = stage.getContext("2d"),
    palette = theme(!dark);
  const ratio = Math.min(3, Math.max(2, window.devicePixelRatio || 1));
  stage.width = Math.round(width * ratio);
  stage.height = Math.round(canvasHeight * ratio);
  stage.style.height = canvasHeight + "px";
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  function box(x, y, w, h, fill, edge, thickness = 1, radius = 0) {
    ctx.beginPath();
    if (radius) ctx.roundRect(x, y, w, h, radius);
    else ctx.rect(x, y, w, h);
    if (fill) {
      ctx.fillStyle = fill;
      ctx.fill();
    }
    if (edge) {
      ctx.lineWidth = thickness;
      ctx.strokeStyle = edge;
      ctx.stroke();
    }
  }
  function line(x, y, x2, y2, color, size = 1) {
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x2, y2);
    ctx.lineWidth = size;
    ctx.strokeStyle = color;
    ctx.stroke();
  }
  function dot(x, y, r, fill, stroke, size = 1) {
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fillStyle = fill;
    ctx.fill();
    if (stroke) {
      ctx.lineWidth = size;
      ctx.strokeStyle = stroke;
      ctx.stroke();
    }
  }
  function label(s, x, y, color, size = 11.5, weight = 400, font = mono, align = "center") {
    ctx.fillStyle = color;
    ctx.textAlign = align;
    ctx.textBaseline = "middle";
    ctx.font = weight + " " + size + "px " + font;
    ctx.fillText(s, x, y);
  }
  function clip(x, y, w, h) {
    ctx.save();
    ctx.beginPath();
    ctx.rect(x, y, w, h);
    ctx.clip();
  }

  const { overview, ticks, heat } = createTimeline({
    ctx,
    view,
    palette,
    box,
    line,
    label,
    clip,
    mono,
  });
  function symbol(k, val, x, y, dx, dy, on, cut) {
    const pair = isPair(k),
      link = pair && k !== "D",
      dim = Math.min(dx, dy);
    const color = on ? palette.signal : palette.focus;
    const tiny = dim < 18,
      framed = dim >= 26;
    const r = Math.min(11, dim * 0.285);
    const thick = dim > 27 ? 1.8 : 1.25;
    if (link) {
      if (on && framed)
        box(
          x - r - 5,
          (cut < 0 ? y + dy : y) - r - 5,
          2 * r + 10,
          (cut ? 0 : dy) + 2 * r + 10,
          palette.select,
          palette.outline,
          1.35,
          2.25,
        );
      line(x, cut < 0 ? y + dy / 2 : y, x, cut > 0 ? y + dy / 2 : y + dy, color, on ? 2.25 : thick);
      if (k === "W") {
        const a = r * 0.6;
        for (const v of cut < 0 ? [y + dy] : cut > 0 ? [y] : [y, y + dy]) {
          if (on) box(x - r, v - r, 2 * r, 2 * r, color, null, 0, 2);
          for (const s of [-1, 1])
            line(x - a, v - a * s, x + a, v + a * s, on ? palette.bg : color, thick);
        }
      } else {
        if (cut >= 0) dot(x, y, r * 0.43, color);
        if (cut > 0) return;
        if (k === "K") dot(x, y + dy, r * 0.43, color);
        else {
          dot(x, y + dy, r, on ? color : palette.washed, color, thick);
          line(x - r, y + dy, x + r, y + dy, on ? palette.bg : color, thick * 0.9);
          line(x, y + dy - r, x, y + dy + r, on ? palette.bg : color, thick * 0.9);
        }
      }
      return;
    }
    const showAngle = val && dx >= 54 && dy >= 43;
    const tint = val || k === "S" || k === "T";
    const fg = on ? palette.bg : tint ? palette.rotation : palette.ink;
    const edge = on ? palette.signal : tint ? palette.rotationEdge : palette.gate,
      fill = on ? palette.signal : tint ? palette.rotationFace : palette.face;
    const w = showAngle
      ? Math.min(54, dx - 9)
      : Math.min(k === "D" ? 36 : val ? 32 : 29, dx - 6, dy - 5);
    const h = (showAngle ? Math.min(43, dy - 6) : Math.min(29, dy - 5)) + (pair && !cut ? dy : 0);
    const cy = y + (cut < 0 ? dy : pair && !cut ? dy / 2 : 0);
    box(
      x - w / 2,
      cy - h / 2,
      w,
      h,
      tiny ? edge : fill,
      edge,
      on ? 1.6 : 1.05,
      Math.min(2.3, w * 0.16),
    );
    if (tiny) return;
    if (!val) {
      label(k, x, cy + 0.7, fg, Math.min(16, dim * 0.5), 600, sans);
      return;
    }
    const small = w < 25,
      baseline = cy + (showAngle ? -8.3 : 0);
    const sub = k === "D" ? "zz" : k;
    const fs = small ? 11.5 : 15.5,
      ss = small ? 8.5 : 11.4;
    ctx.font = "600 " + fs + "px " + sans;
    const main = ctx.measureText("R").width;
    ctx.font = "500 " + ss + "px " + sans;
    const subwidth = ctx.measureText(sub).width;
    label("R", x - subwidth * 0.5, baseline, fg, fs, 600, sans);
    label(sub, x + main * 0.5 + 0.5, baseline + 4.1, fg, ss, 500, sans);
    if (showAngle) label(val, x, cy + 10, fg, 12.6, 500, sans);
  }
  function main(m, chosen) {
    const { x0, span, dx, dy, q0, rows, y0, height } = m;
    ticks(x0, span, y0 - 15, chosen);
    const { firstRow, endRow, firstMoment, endMoment, alpha } = m;
    const stride = 2 ** Math.max(0, Math.ceil(Math.log2(16 / dy)));
    for (let q = firstRow; q < endRow; q++) {
      const y = y0 + (q + 0.5 - q0) * dy;
      if ((q % stride === 0 || q === 0) && y >= y0 && y < canvasHeight - 8)
        label(
          "q" + q,
          left - 8,
          clamp(y, y0 + 4, canvasHeight - 13),
          palette.quiet,
          12.1,
          400,
          mono,
          "right",
        );
    }
    const cx = left + (chosen.momentCenter - x0) * dx,
      cy = y0 + (chosen.wireCenter - q0) * dy;

    if (alpha < 1) {
      ctx.globalAlpha = 1 - alpha;
      heat(x0, span, q0, rows, y0, height);
      ctx.globalAlpha = 1;
    }
    clip(left, y0 - 5, plot, height + 5);
    if (alpha > 0) {
      ctx.globalAlpha = alpha;
      if (chosen.t >= firstMoment && chosen.t < endMoment) {
        box(cx - dx * 0.5, y0 - 3, dx, height + 3, palette.select);
        box(cx - dx * 0.5, y0 - 5, dx, 2, palette.marker);
      }
      for (let q = firstRow; q < endRow; q++) {
        const y = y0 + (q + 0.5 - q0) * dy;
        line(left, y, width - right, y, palette.wire, 1);
      }
      clip(left, y0, plot, height);

      for (let t = firstMoment; t < endMoment; t++) {
        const x = left + (t + 0.5 - x0) * dx;
        const row = rowAt(t);
        for (let q = Math.max(0, firstRow - 1); q < endRow; q++) {
          const id = t * n + q,
            k = row[q];
          if (k === "." || k === "+" || (q < firstRow && !isPair(k))) continue;
          const y = y0 + (q + 0.5 - q0) * dy;
          const cut = q < firstRow ? -1 : q === endRow - 1 && isPair(k) ? 1 : 0;
          symbol(k, angle(id, k), x, y, dx, dy, id === chosen.id, cut);
          if (cut) {
            if (dy >= 20) {
              const up = cut < 0,
                yy = clamp(y + dy / 2, y0 + 1, y0 + height - 1),
                d = up ? 1 : -1;
              const col = id === chosen.id ? palette.signal : palette.focus;
              line(x - 3, yy + d * 3, x, yy, col, 1.7);
              line(x + 3, yy + d * 3, x, yy, col, 1.7);
            }
          }
        }
      }
      ctx.restore();
    }
    if (alpha < 1) {
      ctx.globalAlpha = 1 - alpha;
      const w = Math.max(7, dx),
        h = Math.max(7, (chosen.b - chosen.a + 1) * dy);
      box(cx - w / 2, cy - h / 2, w, h, null, palette.bg, 4);
      box(cx - w / 2, cy - h / 2, w, h, null, palette.signal, 1.75);
    }
    ctx.restore();
  }

  function draw(m, chosen) {
    ctx.fillStyle = palette.bg;
    ctx.fillRect(0, 0, width, canvasHeight);
    overview(m, chosen);
    main(m, chosen);
  }
  return { draw, single: palette.single, pair: palette.multi };
}
