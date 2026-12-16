import { depth, n, names, total, gate, gateAt, numberAt } from "./circuit.mjs";
import { viewport, clamp, smoothstep, isVisible } from "./viewport.mjs";
import { createRenderer } from "./renderer.mjs";
import { bindGestures } from "./gestures.mjs";

const root = document.getElementById("pq-lichen-zoom"),
  el = (id) => root.querySelector("#zo-" + id);
const stage = el("stage"),
  slider = el("scale"),
  number = el("number"),
  dark = el("dark");

const fmt = (x) => x.toLocaleString("en-US");
let order,
  chosen,
  cam,
  anim,
  frame = 0;
let view = viewport(root.clientWidth),
  renderer;
function draw() {
  const m = view.metrics(cam);
  renderer.draw(m, chosen);
  const first = Math.max(0, Math.floor(m.x0 + 1e-6)),
    last = Math.min(depth - 1, Math.ceil(m.x0 + m.span - 1e-6) - 1);
  const from = Math.max(0, Math.floor(m.q0 + 1e-6)),
    to = Math.min(n - 1, Math.ceil(m.q0 + m.rows - 1e-6) - 1);
  el("span").textContent =
    "Moments " + fmt(first) + "–" + fmt(last) + "   ·   q" + from + "–q" + to;
  slider.value = Math.round((cam.z / view.maxZoom()) * 1000);
  slider.setAttribute("aria-valuetext", fmt(last - first + 1) + " moments in view");
  el("less").disabled = cam.z <= 0;
  el("more").disabled = cam.z >= view.maxZoom() - 0.00001;
  el("fit").disabled = cam.z === 0;
  el("return").hidden = isVisible(m, chosen);
}
function refresh() {
  if (!frame)
    frame = requestAnimationFrame(() => {
      frame = 0;
      draw();
    });
}
function stop() {
  if (anim) {
    cancelAnimationFrame(anim.id);
    anim = null;
  }
}
function setView(c) {
  stop();
  cam = view.constrain(c);
  refresh();
}
function animate(c) {
  stop();
  const to = view.constrain(c),
    from = cam;
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
    setView(to);
    return;
  }
  const begin = performance.now();
  const duration = 180 + Math.min(250, Math.abs(to.z - from.z) * 40);
  function tick(now) {
    const u = clamp((now - begin) / duration, 0, 1),
      v = smoothstep(u);
    const z = from.z + (to.z - from.z) * v;
    const k =
      Math.abs(to.z - from.z) < 0.001 ? v : Math.expm1(from.z - z) / Math.expm1(from.z - to.z);
    cam = view.constrain({ z, x: from.x + (to.x - from.x) * k, y: from.y + (to.y - from.y) * k });
    if (u < 1) anim.id = requestAnimationFrame(tick);
    else {
      cam = to;
      anim = null;
    }
    draw();
  }
  anim = { to, id: requestAnimationFrame(tick) };
}
function reveal() {
  cam = view.reveal(cam, chosen);
}
function select(value) {
  order = clamp(value, 1, total);
  chosen = gate(gateAt(order));
  if (number.valueAsNumber !== order) number.value = order;
  const { t, a, b, k, val } = chosen;
  el("when").textContent = "Moment " + fmt(t);
  el("what").textContent =
    names[k] + "  q" + a + (a === b ? "" : (k === "C" ? " → q" : k === "W" ? " ↔ q" : ", q") + b);
  el("angle").textContent = val ? "θ = " + val + " rad" : "";
  el("back").disabled = order === 1;
  el("forward").disabled = order === total;
}
function step(direction) {
  stop();
  select(order + direction);
  reveal();
  draw();
}
function seek() {
  if (!number.reportValidity()) return;
  stop();
  select(number.valueAsNumber);
  cam = view.constrain(
    view.aligned(chosen.momentCenter, chosen.wireCenter, Math.max(cam.z, view.detailZoom())),
  );
  draw();
}
function themeChange() {
  renderer = createRenderer(stage, view, dark.checked);
  el("single").style.background = renderer.single;
  el("pair").style.background = renderer.pair;
}
function zoomTo(z) {
  const m = view.metrics(cam),
    anchor = isVisible(m, chosen) ? { x: chosen.momentCenter, y: chosen.wireCenter } : cam;
  const next = view.params(z);
  const x = anchor.x + ((cam.x - anchor.x) * next.span) / m.span;
  const y = anchor.y + ((cam.y - anchor.y) * next.rows) / m.rows;
  return view.constrain({ z, x, y });
}
function zoomBy(sign) {
  const z = clamp((anim?.to.z ?? cam.z) + sign * Math.log(1.7), 0, view.maxZoom());
  animate(zoomTo(z));
}

function center(x, y, z = cam.z) {
  return { x, y, z };
}

const cancelClick = bindGestures(stage, {
  current: () => ({ view, cam }),
  stop,
  setView,
  animate,
  choose(id) {
    select(numberAt(id));
    reveal();
    draw();
  },
});
root.addEventListener("pointerdown", (e) => {
  if (e.target !== stage) cancelClick();
});
el("less").onclick = () => zoomBy(-1);
el("more").onclick = () => zoomBy(1);
el("fit").onclick = () => animate(center(depth / 2, n / 2, 0));
el("detail").onclick = () =>
  animate(
    isVisible(view.metrics(cam), chosen)
      ? view.aligned(chosen.momentCenter, chosen.wireCenter, view.detailZoom())
      : view.aligned(cam.x, cam.y, view.detailZoom()),
  );
el("back").onclick = () => step(-1);
el("forward").onclick = () => step(1);
el("go").onclick = seek;
el("return").onclick = () =>
  animate(view.aligned(chosen.momentCenter, chosen.wireCenter, Math.max(view.detailZoom(), cam.z)));
dark.onchange = () => {
  themeChange();
  draw();
};
slider.oninput = () => setView(zoomTo((+slider.value / 1000) * view.maxZoom()));
window.addEventListener(
  "keydown",
  (e) => {
    if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey) return;
    cancelClick();
    const k = e.key;
    const dir = k === "ArrowRight" || k === "ArrowUp" ? 1 : -1;
    if (e.target === number) {
      if (k === "Enter") {
        e.preventDefault();
        seek();
        if (number.validity.valid) number.blur();
      }
      if (k === "ArrowUp" || k === "ArrowDown") {
        e.preventDefault();
        const v = Number.isInteger(number.valueAsNumber) ? number.valueAsNumber : order;
        number.value = clamp(v + dir, 1, total);
        seek();
      }
      return;
    }
    if (e.target === slider && k.startsWith("Arrow")) return;
    if (k === "ArrowLeft" || k === "ArrowRight") {
      e.preventDefault();
      if (e.shiftKey) {
        setView(center(cam.x + dir, cam.y));
      } else step(dir);
    } else if (k === "ArrowUp" || k === "ArrowDown") {
      e.preventDefault();
      setView(center(cam.x, cam.y - dir));
    } else if (k === "+" || k === "=" || k === "-") {
      e.preventDefault();
      zoomBy(k === "-" ? -1 : 1);
    }
  },
  true,
);
el("stats").textContent = fmt(total) + " gates · " + n + " qubits · " + fmt(depth) + " moments";
themeChange();
select(Math.floor(total / 2) + 1);
cam = view.constrain(view.aligned(chosen.momentCenter, chosen.wireCenter, view.detailZoom()));
draw();

new ResizeObserver(() => {
  if (root.clientWidth === view.width) return;
  stop();
  const old = view.metrics(cam),
    full = cam.z === 0,
    detail = Math.abs(cam.z - view.detailZoom()) < 0.001;
  view = viewport(root.clientWidth);
  themeChange();
  cam.z = full ? 0 : detail ? view.detailZoom() : view.level(old.dx);
  cam = view.constrain(detail ? view.aligned(cam.x, cam.y, cam.z) : cam);
  if (isVisible(old, chosen)) reveal();
  draw();
}).observe(root);
