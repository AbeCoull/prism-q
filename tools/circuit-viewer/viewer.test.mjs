import { test } from "node:test";
import assert from "node:assert/strict";
import { depth, n, total, ordinal, pairs, rowAt, gate, gateAt, numberAt } from "./circuit.mjs";
import { viewport, isVisible, left } from "./viewport.mjs";
import { clickSequence } from "./gestures.mjs";

const view = viewport(992);
const selected = gate(gateAt(500001));
const camera = view.aligned(selected.momentCenter, selected.wireCenter, view.detailZoom());
const screen = view.metrics(camera);

test("the moment index counts each pair once and stops at one million gates", () => {
  assert.equal(depth, 13873);
  assert.equal(ordinal.at(-1), total);
  assert.equal(
    pairs.reduce((sum, count) => sum + count),
    283303,
  );
  assert.deepEqual([selected.t, selected.a, selected.k, selected.val], [6915, 41, "z", "−π/2"]);
  for (const index of [1, 28132, 28133, 500000, 500001, 500002, total]) {
    const id = gateAt(index);
    assert.equal(numberAt(id), index);
    assert.doesNotMatch(gate(id).k, /[.+]/);
  }
  assert.throws(() => gateAt(total + 1), RangeError);
});

test("rebuilding evicted rows preserves the gate numbers and endpoint counts", () => {
  const saved = rowAt(selected.t);
  for (let t = 0; t < depth; t++) {
    const row = rowAt(t);
    assert.equal(row.length, n);
    let gates = 0,
      paired = 0;
    for (const code of row) {
      if (code === "+") paired++;
      else if (code !== ".") gates++;
    }
    assert.equal(gates, ordinal[t + 1] - ordinal[t]);
    assert.equal(paired, pairs[t]);
  }
  assert.equal(rowAt(selected.t), saved);
  assert.equal(gateAt(500001), selected.id);
});

test("timeline double click navigates once at the position of the first click", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const destinations = [];
  const sequence = clickSequence((action, double) =>
    destinations.push(double ? action.double : action.single),
  );
  const point = { x: 746, y: 145 };
  const target = view.tap(point, camera);
  sequence.click(target, 1);
  t.mock.timers.tick(50);
  sequence.click(view.tap(point, target.single), 2);
  t.mock.timers.tick(500);
  assert.equal(destinations.length, 1);
  assert.equal(destinations[0].x, 6975.5);
  assert.equal(destinations[0].z, view.detailZoom());
  sequence.click(target, 1);
  t.mock.timers.tick(500);
  assert.deepEqual(destinations[1], target.single);
  sequence.click(target, 1);
  sequence.cancel();
  t.mock.timers.tick(500);
  assert.equal(destinations.length, 2);
});

test("wire labels, tick labels and margins cannot select a gate or move the camera", () => {
  for (const [x, y] of [
    [25, 432],
    [982, 432],
    [45, 240],
    [500, 608],
    [15, 145],
    [500, 95],
    [12, 40],
  ]) {
    assert.equal(view.tap({ x, y }, camera), null);
  }
  const point = {
    x: left + (selected.momentCenter - screen.x0) * screen.dx,
    y: screen.y0 + (selected.wireCenter - screen.q0) * screen.dy,
  };
  assert.equal(view.tap(point, camera).id, selected.id);
});

test("a clipped column is absent from both selection and hit testing until Locate", () => {
  const panned = { ...camera, x: camera.x + 422 / screen.dx };
  const m = view.metrics(panned);
  const x = left + (selected.momentCenter - m.x0) * m.dx;
  assert.ok(x > left);
  assert.equal(isVisible(m, selected), false);
  assert.equal(view.hit({ x, y: 432 }, m), null);
  const restored = view.metrics(view.reveal(panned, selected));
  assert.ok(isVisible(restored, selected));
});

test("the visible end of a partially hidden pair selects the whole gate", () => {
  const op = gate((selected.t - 1) * n + 43);
  assert.equal(op.b, 44);
  const m = view.metrics({ ...camera, y: 47.5 });
  const x = left + (op.momentCenter - m.x0) * m.dx;
  assert.equal(m.firstRow, op.b);
  assert.ok(isVisible(m, op));
  assert.equal(view.hit({ x, y: m.y0 + m.dy / 2 }, m).id, op.id);
  const clipped = view.metrics({ ...camera, y: 45 });
  assert.equal(isVisible(clipped, selected), false);
  assert.equal(
    view.hit(
      { x: left + (selected.momentCenter - clipped.x0) * clipped.dx, y: clipped.y0 + 1 },
      clipped,
    ),
    null,
  );
});

test("zooming and panning keep the camera inside the circuit at every scale", () => {
  for (const width of [288, 704, 992]) {
    const v = viewport(width);
    for (const z of [0, v.detailZoom() / 2, v.detailZoom(), v.maxZoom()]) {
      for (const pos of [-100, depth + 100]) {
        const m = v.metrics(v.constrain({ x: pos, y: pos, z }));
        assert.ok(m.x0 >= -1e-6 && m.x0 + m.span <= depth + 1e-6);
        assert.ok(m.q0 >= -1e-6 && m.q0 + m.rows <= n + 1e-6);
      }
    }
  }
});
