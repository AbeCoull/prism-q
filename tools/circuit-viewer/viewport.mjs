import { n, depth, rowAt } from "./circuit.mjs";
export const canvasHeight = 617,
  top = 86,
  left = 44,
  right = 12;
export const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
export const smoothstep = (x) => {
  const v = clamp(x, 0, 1);
  return v * v * (3 - 2 * v);
};

export function viewport(width) {
  const plot = Math.max(1, width - left - right);
  function params(zoom) {
    const span = depth * Math.exp(-zoom);
    const dx = plot / span;
    const show = smoothstep((Math.log2(dx) + 1.6) / 2.2);
    const y0 = top + 27 + Math.round(144 * show),
      height = canvasHeight - y0 - 10;
    const dy = clamp((dx * height) / (7 * gateSpacing()), height / n, height / 4);
    return { span, dx, dy, y0, height, rows: height / dy, show };
  }
  function constrain(c) {
    const m = params(c.z);
    return {
      z: c.z,
      x: clamp(c.x, m.span / 2, depth - m.span / 2),
      y: clamp(c.y, m.rows / 2, n - m.rows / 2),
    };
  }
  function metrics(c) {
    const m = params(c.z);
    m.x0 = c.x - m.span / 2;
    m.q0 = c.y - m.rows / 2;
    m.local = Math.min(depth, Math.max(m.span * 17, Math.min(200, plot / 1.6)));
    m.start = clamp(c.x - m.local / 2, 0, depth - m.local);
    m.alpha = smoothstep((m.dy - 7) / 6);
    const margin = m.dy < 13 ? 0 : Math.min(23 / m.dy, 0.46);
    m.firstRow = Math.max(0, Math.ceil(m.q0 + margin - 0.5));
    m.endRow = Math.min(n, 1 + Math.floor(m.q0 + m.rows - margin - 0.5));
    const inset = Math.min(27 / m.dx, 0.43);
    m.firstMoment = Math.max(0, Math.ceil(m.x0 + inset - 0.5));
    m.endMoment = Math.min(depth, Math.floor(m.x0 + m.span - inset - 0.5) + 1);
    m.localTop = top + 22 * m.show;
    m.localHeight = 114 * m.show;
    return m;
  }
  function level(dx) {
    return clamp(Math.log((depth * dx) / plot), 0, maxZoom());
  }
  function maxZoom() {
    return Math.log((116 * depth) / plot);
  }
  function gateSpacing() {
    return plot / Math.max(3, Math.round(plot / 65));
  }
  function detailZoom() {
    return level(gateSpacing());
  }
  function aligned(x, y, z) {
    const m = params(z);
    return {
      z,
      x: Math.round(x - m.span / 2) + m.span / 2,
      y: Math.round(y - m.rows / 2) + m.rows / 2,
    };
  }

  function zoomAt(z, x, y, zone, m) {
    const next = params(z),
      f = clamp((x - left) / plot, 0, 1);
    if (zone === "main") {
      const t = m.x0 + f * m.span,
        q = m.q0 + (y - m.y0) / m.dy;
      return {
        z,
        x: t + (0.5 - f) * next.span,
        y: q + next.rows / 2 - clamp((y - next.y0) / next.height, 0, 1) * next.rows,
      };
    }
    if (zone === "global") return { z, x: f * depth, y: m.q0 + m.rows / 2 };
    const nextSpan = metrics({ x: 0, y: 0, z }).local;
    return { z, x: m.start + m.local * f + (0.5 - f) * nextSpan, y: m.q0 + m.rows / 2 };
  }

  function region({ x, y }, m) {
    if (x < left || x >= left + plot) return null;
    if (y >= 21 && y < 75) return "global";
    if (m.show > 0.08 && y >= m.localTop && y < m.localTop + m.localHeight) return "local";
    if (y >= m.y0 && y < m.y0 + m.height) return "main";
    return null;
  }
  function hit({ x, y }, m) {
    if (region({ x, y }, m) !== "main") return null;
    const momentCenter = m.x0 + (x - left) / m.dx,
      wireCenter = m.q0 + (y - m.y0) / m.dy;
    const q = Math.floor(wireCenter),
      t = Math.floor(momentCenter);
    if (m.alpha > 0 && !cellVisible(m, t, q)) return null;
    const id = t * n + q,
      code = rowAt(t)[q];
    return { momentCenter, wireCenter, id: code === "." ? null : code === "+" ? id - 1 : id };
  }
  function tap(point, cam) {
    const m = metrics(cam),
      zone = region(point, m);
    if (!zone) return null;
    const f = (point.x - left) / plot;
    if (zone === "global") {
      const x = f * depth,
        y = cam.y;
      return {
        single: { x, y, z: Math.max(cam.z, level(plot / 250)) },
        double: { x, y, z: detailZoom() },
      };
    }
    if (zone === "local") {
      const x = m.start + f * m.local,
        y = (n * (point.y - m.localTop)) / m.localHeight;
      return { single: { x, y, z: cam.z }, double: { x, y, z: detailZoom() } };
    }
    const item = hit(point, m);
    if (!item) return null;
    const { momentCenter: x, wireCenter: y, id } = item;
    const double = { x, y, z: cam.z < detailZoom() - 0.05 ? detailZoom() : maxZoom() };
    if (m.dy < 17)
      return {
        single: { x, y, z: Math.min(detailZoom(), cam.z + Math.log(6)) },
        double,
        animate: true,
      };
    return { id, double };
  }

  function reveal(cam, chosen) {
    const m = metrics(cam);
    const target = aligned(chosen.momentCenter, chosen.wireCenter, cam.z);
    const x = chosen.t < m.x0 - 1e-6 || chosen.t + 1 > m.x0 + m.span + 1e-6 ? target.x : cam.x;
    const y = chosen.a < m.q0 - 1e-6 || chosen.b + 1 > m.q0 + m.rows + 1e-6 ? target.y : cam.y;
    return constrain({ x, y, z: cam.z });
  }

  return {
    width,
    plot,
    params,
    constrain,
    metrics,
    level,
    maxZoom,
    detailZoom,
    aligned,
    zoomAt,
    region,
    hit,
    tap,
    reveal,
  };
}

function cellVisible(m, t, q) {
  return t >= m.firstMoment && t < m.endMoment && q >= m.firstRow && q < m.endRow;
}
export function isVisible(m, op) {
  if (m.alpha === 0)
    return (
      op.momentCenter >= m.x0 &&
      op.momentCenter < m.x0 + m.span &&
      op.b + 0.5 >= m.q0 &&
      op.a + 0.5 < m.q0 + m.rows
    );
  return cellVisible(m, op.t, op.a) || cellVisible(m, op.t, op.b);
}
