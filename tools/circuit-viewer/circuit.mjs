import { seedRows } from "./seed.mjs";

export const n = seedRows[0].length,
  total = 1_000_000;
const seedDepth = seedRows.length;
export const names = {
  H: "Hadamard",
  X: "Pauli X",
  Y: "Pauli Y",
  Z: "Pauli Z",
  S: "S",
  T: "T",
  C: "CX",
  K: "CZ",
  W: "SWAP",
  D: "Rzz",
  x: "Rx",
  y: "Ry",
  z: "Rz",
};

const angles = ["π/8", "π/4", "π/2", "3π/4", "−π/8", "−π/4", "−π/2", "−3π/4"];
function mixGateTypes() {
  let seed = 42;
  function next(n) {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return Math.floor((seed / 4294967296) * n);
  }
  const rows = seedRows.map((row) =>
    row.replace(/[HSTXYZC]/g, (code) =>
      code === "C" ? "CKWD"[next(4)] : next(3) === 0 ? "xyz"[next(3)] : code,
    ),
  );
  const turns = new Map();
  for (const [t, row] of rows.entries())
    for (let q = 0; q < n; q++)
      if ("xyzD".includes(row[q])) turns.set(t * n + q, angles[next(angles.length)]);
  return { rows, turns };
}
const initial = mixGateTypes();

function hash(x) {
  x = Math.imul(x ^ (x >>> 16), 0x7feb352d);
  x = Math.imul(x ^ (x >>> 15), 0x846ca68b);
  return (x ^ (x >>> 16)) >>> 0;
}
function layer(t, limit, out) {
  const profile = hash(42 + Math.floor((t - seedDepth) / 176));
  const activity = 95 + (profile % 150),
    coupling = 24 + ((profile >>> 10) % 105);
  let seed = hash(t + 42),
    gates = 0,
    paired = 0;
  for (let q = 0; q < n; q++) {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    if (seed >>> 24 >= activity || gates === limit) {
      if (out) out[q] = ".";
      continue;
    }
    gates++;
    if (((seed >>> 16) & 255) < coupling && q + 1 < n) {
      if (out) {
        out[q] = "CKWD"[(seed >>> 13) & 3];
        out[q + 1] = "+";
      }
      q++;
      paired++;
    } else if (out) out[q] = "HXYZSTxyz"[(seed >>> 5) % 9];
  }
  return [gates, paired];
}

const isGate = (k) => k !== "." && k !== "+";
function buildIndex() {
  const ordinal = [0],
    pairs = [];
  for (const row of seedRows) {
    let count = 0,
      both = 0;
    for (const k of row) {
      if (isGate(k)) count++;
      if (k === "C") both++;
    }
    ordinal.push(ordinal.at(-1) + count);
    pairs.push(both);
  }
  for (let t = seedDepth; ordinal[t] < total; t++) {
    const [count, both] = layer(t, total - ordinal[t]);
    ordinal.push(ordinal[t] + count);
    pairs.push(both);
  }
  return { ordinal: Uint32Array.from(ordinal), pairs: Uint8Array.from(pairs) };
}
export const { ordinal, pairs } = buildIndex(),
  depth = pairs.length;
const cache = Array(512);
export function rowAt(t) {
  if (t < seedDepth) return initial.rows[t];
  const slot = t % cache.length;
  if (cache[slot]?.moment !== t) {
    const row = Array(n);
    layer(t, total - ordinal[t], row);
    cache[slot] = { moment: t, row: row.join("") };
  }
  return cache[slot].row;
}

export const isPair = (k) => "CKWD".includes(k);
export const angle = (id, k) =>
  "xyzD".includes(k)
    ? id < n * seedDepth
      ? initial.turns.get(id)
      : angles[hash(id + 42) % 8]
    : "";
export function gateAt(order) {
  if (!Number.isInteger(order) || order < 1 || order > total)
    throw new RangeError("Gate number out of bounds");
  let lo = 0,
    hi = depth;
  while (hi - lo > 1) {
    const mid = (lo + hi) >>> 1;
    if (ordinal[mid] < order) lo = mid;
    else hi = mid;
  }
  let remaining = order - ordinal[lo];
  const row = rowAt(lo);
  for (let q = 0; q < n; q++) {
    if (isGate(row[q]) && --remaining === 0) return lo * n + q;
  }
  throw new Error("Inconsistent moment index");
}
export function numberAt(id) {
  const t = Math.floor(id / n);
  let count = ordinal[t];
  const row = rowAt(t);
  for (let q = 0; q <= id % n; q++) if (isGate(row[q])) count++;
  return count;
}
export function gate(id) {
  const t = Math.floor(id / n),
    a = id % n,
    k = rowAt(t)[a],
    b = isPair(k) ? a + 1 : a;
  return { id, k, a, b, t, momentCenter: t + 0.5, wireCenter: (a + b + 1) / 2, val: angle(id, k) };
}
