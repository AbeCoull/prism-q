import { depth, n } from "./circuit.mjs";
import { canvasHeight, clamp } from "./viewport.mjs";

export function clickSequence(apply) {
  let first = null,
    pending;
  function cancel() {
    clearTimeout(pending);
    first = null;
  }
  function click(target, count) {
    if (count === 2 && first) {
      const action = first;
      cancel();
      apply(action, true);
      return;
    }
    cancel();
    if (!target) return;
    first = target;
    if (target.single) pending = setTimeout(() => apply(target, false), 220);
    else apply(target, false);
  }
  return { click, cancel };
}

export function bindGestures(stage, { current, stop, setView, animate, choose }) {
  const taps = clickSequence((target, double) => {
    if (double) animate(target.double);
    else if (target.animate) animate(target.single);
    else if (target.single) setView(target.single);
    else if (target.id != null) choose(target.id);
  });

  function at(e) {
    const r = stage.getBoundingClientRect(),
      {
        view: { width },
      } = current();
    return {
      x: ((e.clientX - r.left) * width) / r.width,
      y: ((e.clientY - r.top) * canvasHeight) / r.height,
    };
  }

  const pointers = new Map();
  let drag = null,
    clickTarget = null;
  function gesture() {
    const pts = [...pointers.values()];
    const [a, b] = pts;
    return b
      ? { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, d: Math.max(3, Math.hypot(b.x - a.x, b.y - a.y)) }
      : { ...a, d: 0 };
  }
  function begin(moved = false) {
    const point = gesture(),
      { view, cam } = current(),
      m = view.metrics(cam);
    drag = { ...point, m, view, cam, zone: view.region(point, m), moved };
  }
  stage.onpointerdown = (e) => {
    if (e.button !== 0 || pointers.size > 1) return;
    const { view, cam } = current();
    const point = at(e);
    if (!pointers.size && !view.region(point, view.metrics(cam))) return;
    clickTarget = null;
    stop();
    stage.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, point);
    begin(pointers.size === 2);
    if (document.activeElement instanceof HTMLInputElement) document.activeElement.blur();
  };
  stage.onpointermove = (e) => {
    if (!pointers.has(e.pointerId)) return;
    pointers.set(e.pointerId, at(e));
    const point = gesture(),
      { m, zone, x, y, d, cam: c } = drag;
    const dx = point.x - x,
      dy = point.y - y;
    if (!drag.moved && Math.hypot(dx, dy) < 3) return;
    if (!zone) return;
    taps.cancel();
    drag.moved = true;
    const { zoomAt, params, maxZoom, plot } = drag.view;
    if (d) {
      const z = clamp(c.z + Math.log(point.d / d), 0, maxZoom());
      const target = zoomAt(z, x, y, zone, m),
        next = params(z);
      if (zone === "main") {
        target.x -= dx / next.dx;
        target.y -= dy / next.dy;
      }
      setView(target);
    } else if (zone === "main") setView({ x: c.x - dx / m.dx, y: c.y - dy / m.dy, z: c.z });
    else if (zone === "local")
      setView({ x: c.x + (dx * m.local) / plot, y: c.y + (dy * n) / m.localHeight, z: c.z });
    else setView({ ...c, x: c.x + (dx * depth) / plot });
  };
  function finish(e) {
    if (!pointers.delete(e.pointerId)) return;
    if (pointers.size) {
      begin(true);
      return;
    }

    if (!drag.moved && e.type === "pointerup") {
      clickTarget = drag.view.tap(drag, drag.cam);
    } else {
      taps.cancel();
    }
    drag = null;
  }
  stage.onpointerup = stage.onpointercancel = stage.onlostpointercapture = finish;
  stage.onclick = (e) => {
    if (clickTarget) taps.click(clickTarget, e.detail);
    clickTarget = null;
  };
  stage.addEventListener(
    "wheel",
    (e) => {
      const { view, cam } = current(),
        { plot, zoomAt, maxZoom } = view;
      const m = view.metrics(cam),
        { x, y } = at(e),
        zone = view.region({ x, y }, m);
      if (!zone) return;
      taps.cancel();
      e.preventDefault();
      const multiplier = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? canvasHeight : 1;
      if (e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY)) {
        const dist = e.deltaX || e.deltaY;
        const span = zone === "global" ? depth : zone === "local" ? m.local : m.span;
        setView({ ...cam, x: cam.x + (dist * multiplier * span) / plot });
      } else {
        const z = clamp(
          cam.z - clamp(e.deltaY * multiplier * (e.ctrlKey ? 0.012 : 0.0032), -0.7, 0.7),
          0,
          maxZoom(),
        );
        if (z !== cam.z) setView(zoomAt(z, x, y, zone, m));
      }
    },
    { passive: false },
  );

  return taps.cancel;
}
