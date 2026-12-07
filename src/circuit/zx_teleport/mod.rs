//! Budgeted ZX phase teleportation for reducing non-Clifford rotation counts.

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};
use std::time::Instant;

use super::{Circuit, Instruction};
use crate::error::{PrismError, Result};
use crate::gates::Gate;
use crate::hash::FxHashMap;

const DEFAULT_MAX_MILLIS: u64 = 5;
const DEFAULT_MAX_OPS: usize = 200_000;
const DEFAULT_ANGLE_TOL: f64 = 1e-11;

/// Configuration for [`Circuit::zx_phase_teleport`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZxTeleportOptions {
    /// Wall time budget in milliseconds (`0` disables the wall time cap).
    pub max_millis: u64,
    /// Maximum graph rewrite operations before stopping with partial teleports.
    pub max_ops: usize,
    /// Tolerance in radians for snapping merged angles to Clifford or `pi/4` multiples.
    pub angle_tolerance: f64,
}

impl Default for ZxTeleportOptions {
    fn default() -> Self {
        Self {
            max_millis: DEFAULT_MAX_MILLIS,
            max_ops: DEFAULT_MAX_OPS,
            angle_tolerance: DEFAULT_ANGLE_TOL,
        }
    }
}

impl ZxTeleportOptions {
    pub fn with_max_millis(mut self, max_millis: u64) -> Self {
        self.max_millis = max_millis;
        self
    }

    pub fn with_max_ops(mut self, max_ops: usize) -> Self {
        self.max_ops = max_ops;
        self
    }

    pub fn with_angle_tolerance(mut self, angle_tolerance: f64) -> Self {
        self.angle_tolerance = angle_tolerance;
        self
    }
}

/// Summary returned alongside the rewritten circuit by [`Circuit::zx_phase_teleport`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZxTeleportReport {
    pub non_clifford_before: usize,
    pub non_clifford_after: usize,
    pub t_count_before: usize,
    pub t_count_after: usize,
    pub teleports: usize,
    pub graph_ops: usize,
    pub budget_reached: bool,
}

#[derive(Clone, Copy, Debug)]
struct PhaseVar {
    gate_idx: usize,
    sign: i8,
}

#[derive(Clone, Copy, Debug)]
enum PhaseGateKind {
    Rz,
    Phase,
    Rx,
    Ry,
    Rzz,
}

#[derive(Clone, Debug)]
struct Vertex {
    alive: bool,
    is_boundary: bool,
    from_boundary: bool,
    phase: f64,
    var: Option<PhaseVar>,
    neighbors: Vec<usize>,
}

struct ZxGraph {
    verts: Vec<Vertex>,
    angles: Vec<Option<f64>>,
    teleports: usize,
    edge_ops: usize,
    tol: f64,
}

#[inline]
fn wrap_angle(a: f64, tol: f64) -> f64 {
    let mut x = a.rem_euclid(TAU);
    if x > PI {
        x -= TAU;
    }
    if (x + PI).abs() <= tol {
        PI
    } else if x.abs() <= tol {
        0.0
    } else {
        x
    }
}

#[inline]
fn clifford_quarter(phase: f64, tol: f64) -> Option<u8> {
    let a = phase.rem_euclid(TAU);
    let q = (a / FRAC_PI_2).round();
    if (a - q * FRAC_PI_2).abs() <= tol {
        Some((q as i64).rem_euclid(4) as u8)
    } else {
        None
    }
}

#[inline]
fn is_pauli_phase(phase: f64, tol: f64) -> Option<u8> {
    match clifford_quarter(phase, tol) {
        Some(0) => Some(0),
        Some(2) => Some(1),
        _ => None,
    }
}

#[inline]
fn is_proper_clifford_phase(phase: f64, tol: f64) -> Option<i8> {
    match clifford_quarter(phase, tol) {
        Some(1) => Some(1),
        Some(3) => Some(-1),
        _ => None,
    }
}

fn count_non_clifford_and_t(circuit: &Circuit, tol: f64) -> (usize, usize) {
    let mut non_cliff = 0usize;
    let mut t_count = 0usize;
    for inst in &circuit.instructions {
        let Instruction::Gate { gate, .. } = inst else {
            continue;
        };
        match *gate {
            Gate::T | Gate::Tdg => {
                non_cliff += 1;
                t_count += 1;
            }
            Gate::Rz(a) | Gate::P(a) | Gate::Rx(a) | Gate::Ry(a) | Gate::Rzz(a)
                if clifford_quarter(a, tol).is_none() =>
            {
                non_cliff += 1;
                let aw = wrap_angle(a, tol).abs();
                if (aw - FRAC_PI_4).abs() <= tol || (aw - 3.0 * FRAC_PI_4).abs() <= tol {
                    t_count += 1;
                }
            }
            Gate::Id
            | Gate::X
            | Gate::Y
            | Gate::Z
            | Gate::H
            | Gate::S
            | Gate::Sdg
            | Gate::SX
            | Gate::SXdg
            | Gate::Rz(_)
            | Gate::P(_)
            | Gate::Rx(_)
            | Gate::Ry(_)
            | Gate::Rzz(_)
            | Gate::Cx
            | Gate::Cz
            | Gate::Swap
            | Gate::Cu(_)
            | Gate::Mcu(_)
            | Gate::Fused(_)
            | Gate::BatchPhase(_)
            | Gate::BatchRzz(_)
            | Gate::DiagonalBatch(_)
            | Gate::MultiFused(_)
            | Gate::Fused2q(_)
            | Gate::Multi2q(_)
            | Gate::QftBlock { .. }
            | Gate::PauliRot(_)
            | Gate::MultiPauliRot(_)
            | Gate::Unitary(_) => {}
        }
    }
    (non_cliff, t_count)
}

impl ZxGraph {
    fn new(num_instructions: usize, tol: f64) -> Self {
        Self {
            verts: Vec::with_capacity(num_instructions * 2),
            angles: vec![None; num_instructions],
            teleports: 0,
            edge_ops: 0,
            tol,
        }
    }

    fn add_vertex(&mut self, is_boundary: bool, phase: f64, var: Option<PhaseVar>) -> usize {
        let id = self.verts.len();
        self.verts.push(Vertex {
            alive: true,
            is_boundary,
            from_boundary: false,
            phase: wrap_angle(phase, self.tol),
            var,
            neighbors: Vec::with_capacity(4),
        });
        id
    }

    #[inline]
    fn has_edge(&self, u: usize, v: usize) -> bool {
        self.verts[u].neighbors.binary_search(&v).is_ok()
    }

    #[inline]
    fn toggle_edge(&mut self, u: usize, v: usize) {
        self.edge_ops = self.edge_ops.saturating_add(1);
        if u == v {
            self.verts[u].phase = wrap_angle(self.verts[u].phase + PI, self.tol);
            return;
        }
        match self.verts[u].neighbors.binary_search(&v) {
            Ok(pos) => {
                self.verts[u].neighbors.remove(pos);
                let pos2 = self.verts[v].neighbors.binary_search(&u).unwrap();
                self.verts[v].neighbors.remove(pos2);
            }
            Err(pos) => {
                self.verts[u].neighbors.insert(pos, v);
                let pos2 = self.verts[v].neighbors.binary_search(&u).unwrap_err();
                self.verts[v].neighbors.insert(pos2, u);
            }
        }
    }

    fn delete_vertex(&mut self, u: usize) {
        if !self.verts[u].alive {
            return;
        }
        let nbrs = std::mem::take(&mut self.verts[u].neighbors);
        for v in nbrs {
            if let Ok(pos) = self.verts[v].neighbors.binary_search(&u) {
                self.verts[v].neighbors.remove(pos);
            }
        }
        self.verts[u].alive = false;
        self.verts[u].var = None;
    }

    #[inline]
    fn has_boundary_neighbor(&self, u: usize) -> bool {
        self.verts[u]
            .neighbors
            .iter()
            .any(|&w| self.verts[w].is_boundary)
    }

    #[inline]
    fn is_interior(&self, u: usize) -> bool {
        self.verts[u].alive && !self.verts[u].is_boundary && !self.has_boundary_neighbor(u)
    }

    fn absorb_phase(&mut self, dst: usize, src_phase: f64, src_var: Option<PhaseVar>) {
        self.verts[dst].phase = wrap_angle(self.verts[dst].phase + src_phase, self.tol);
        match (self.verts[dst].var, src_var) {
            (Some(va), Some(vb)) => {
                if va.gate_idx != vb.gate_idx {
                    let ang_a = self.angles[va.gate_idx].unwrap();
                    let ang_b = self.angles[vb.gate_idx].unwrap();
                    let rel_sign = f64::from(va.sign * vb.sign);
                    let new_a = wrap_angle(ang_a + rel_sign * ang_b, self.tol);
                    self.angles[va.gate_idx] = Some(new_a);
                    self.angles[vb.gate_idx] = Some(0.0);
                    self.teleports += 1;
                }
            }
            (None, Some(vb)) => {
                self.verts[dst].var = Some(vb);
            }
            _ => {}
        }
    }

    /// Push a `pi` phase on gadget root `g` through the Hadamard edge onto leaf `p`,
    /// negating `p`'s angle and provenance sign.
    fn normalize_gadget(&mut self, g: usize, p: usize) {
        if is_pauli_phase(self.verts[g].phase, self.tol) == Some(1) {
            self.verts[g].phase = 0.0;
            self.verts[p].phase = wrap_angle(-self.verts[p].phase, self.tol);
            if let Some(ref mut v) = self.verts[p].var {
                v.sign = -v.sign;
            }
        }
    }

    fn lcomp(&mut self, u: usize) -> bool {
        if !self.is_interior(u) {
            return false;
        }
        let Some(s) = is_proper_clifford_phase(self.verts[u].phase, self.tol) else {
            return false;
        };
        let nbrs = self.verts[u].neighbors.clone();
        self.delete_vertex(u);
        let shift = -f64::from(s) * FRAC_PI_2;
        for &v in &nbrs {
            self.verts[v].phase = wrap_angle(self.verts[v].phase + shift, self.tol);
        }
        for i in 0..nbrs.len() {
            for j in (i + 1)..nbrs.len() {
                self.toggle_edge(nbrs[i], nbrs[j]);
            }
        }
        true
    }

    fn pivot(&mut self, u: usize, v: usize) -> bool {
        if !self.is_interior(u) || !self.is_interior(v) || !self.has_edge(u, v) {
            return false;
        }
        let (Some(a), Some(b)) = (
            is_pauli_phase(self.verts[u].phase, self.tol),
            is_pauli_phase(self.verts[v].phase, self.tol),
        ) else {
            return false;
        };
        let nu = self.verts[u].neighbors.clone();
        let nv = self.verts[v].neighbors.clone();
        let mut set_a = Vec::new();
        let mut set_b = Vec::new();
        let mut set_c = Vec::new();
        for &w in &nu {
            if w == v {
                continue;
            }
            if nv.binary_search(&w).is_ok() {
                set_c.push(w);
            } else {
                set_a.push(w);
            }
        }
        for &w in &nv {
            if w == u {
                continue;
            }
            if nu.binary_search(&w).is_err() {
                set_b.push(w);
            }
        }

        self.delete_vertex(u);
        self.delete_vertex(v);

        for &x in &set_a {
            for &y in &set_b {
                self.toggle_edge(x, y);
            }
            for &y in &set_c {
                self.toggle_edge(x, y);
            }
        }
        for &x in &set_b {
            for &y in &set_c {
                self.toggle_edge(x, y);
            }
        }
        for &w in &set_c {
            self.verts[w].phase = wrap_angle(self.verts[w].phase + PI, self.tol);
        }
        if a == 1 {
            for &w in set_b.iter().chain(set_c.iter()) {
                self.verts[w].phase = wrap_angle(self.verts[w].phase + PI, self.tol);
            }
        }
        if b == 1 {
            for &w in set_a.iter().chain(set_c.iter()) {
                self.verts[w].phase = wrap_angle(self.verts[w].phase + PI, self.tol);
            }
        }
        true
    }

    fn pivot_gadget(&mut self, u: usize, v: usize) -> bool {
        if !self.is_interior(u) || !self.is_interior(v) || !self.has_edge(u, v) {
            return false;
        }
        if is_pauli_phase(self.verts[u].phase, self.tol).is_none()
            || clifford_quarter(self.verts[v].phase, self.tol).is_some()
            || self.verts[v].neighbors.len() <= 1
        {
            return false;
        }
        let phase_v = self.verts[v].phase;
        let var_v = self.verts[v].var.take();
        self.verts[v].phase = 0.0;
        let g = self.add_vertex(false, 0.0, None);
        let p = self.add_vertex(false, phase_v, var_v);
        self.toggle_edge(v, g);
        self.toggle_edge(g, p);
        let ok = self.pivot(u, v);
        debug_assert!(ok);
        if self.verts[g].alive && self.verts[p].alive {
            self.normalize_gadget(g, p);
        }
        true
    }

    fn pivot_boundary(&mut self, u: usize, b_adj: usize) -> bool {
        if !self.is_interior(u)
            || self.verts[u].from_boundary
            || is_pauli_phase(self.verts[u].phase, self.tol).is_none()
            || !self.verts[b_adj].alive
            || self.verts[b_adj].is_boundary
            || !self.has_boundary_neighbor(b_adj)
            || !self.has_edge(u, b_adj)
            || clifford_quarter(self.verts[b_adj].phase, self.tol).is_some()
        {
            return false;
        }
        let bnd = *self.verts[b_adj]
            .neighbors
            .iter()
            .find(|&&w| self.verts[w].is_boundary)
            .unwrap();
        self.toggle_edge(bnd, b_adj);
        let b1 = self.add_vertex(false, 0.0, None);
        let b0 = self.add_vertex(false, 0.0, None);
        self.verts[b0].from_boundary = true;
        self.toggle_edge(bnd, b1);
        self.toggle_edge(b1, b0);
        self.toggle_edge(b0, b_adj);
        self.pivot_gadget(u, b_adj)
    }

    fn reduce_gadgets(&mut self) -> bool {
        let mut changed = false;
        let mut gadgets: Vec<(usize, usize)> = Vec::new();
        for p in 0..self.verts.len() {
            if !self.is_interior(p) || self.verts[p].neighbors.len() != 1 {
                continue;
            }
            let g = self.verts[p].neighbors[0];
            if !self.is_interior(g)
                || is_pauli_phase(self.verts[g].phase, self.tol).is_none()
                || self.verts[g].neighbors.len() <= 1
            {
                continue;
            }
            gadgets.push((g, p));
        }

        let mut by_targets: FxHashMap<Vec<usize>, (usize, usize)> = FxHashMap::default();
        for (g, p) in gadgets {
            if !self.verts[g].alive || !self.verts[p].alive {
                continue;
            }
            if self.verts[p].neighbors.len() != 1
                || self.verts[p].neighbors[0] != g
                || is_pauli_phase(self.verts[g].phase, self.tol).is_none()
            {
                continue;
            }
            self.normalize_gadget(g, p);
            let targets: Vec<usize> = self.verts[g]
                .neighbors
                .iter()
                .copied()
                .filter(|&w| w != p)
                .collect();
            if targets.len() == 1 {
                let w = targets[0];
                let ph = self.verts[p].phase;
                let var = self.verts[p].var.take();
                self.delete_vertex(p);
                self.delete_vertex(g);
                self.absorb_phase(w, ph, var);
                changed = true;
                continue;
            }
            if targets.is_empty() {
                continue;
            }
            if let Some(&(g0, p0)) = by_targets.get(&targets) {
                if self.verts[g0].alive && self.verts[p0].alive {
                    let ph = self.verts[p].phase;
                    let var = self.verts[p].var.take();
                    self.delete_vertex(p);
                    self.delete_vertex(g);
                    self.absorb_phase(p0, ph, var);
                    if clifford_quarter(self.verts[p0].phase, self.tol) == Some(0) {
                        self.delete_vertex(p0);
                        self.delete_vertex(g0);
                        by_targets.remove(&targets);
                    }
                    changed = true;
                }
            } else {
                by_targets.insert(targets, (g, p));
            }
        }
        changed
    }

    fn simplify(&mut self, max_millis: u64, max_ops: usize, max_edge_ops: usize) -> (usize, bool) {
        let start = Instant::now();
        let mut ops = 0usize;
        let check_budget = |ops: usize, edge_ops: usize| -> bool {
            if ops >= max_ops || edge_ops >= max_edge_ops {
                return true;
            }
            if max_millis > 0 && (ops & 63) == 0 && start.elapsed().as_millis() as u64 >= max_millis
            {
                return true;
            }
            false
        };

        loop {
            let mut progress = false;
            for u in 0..self.verts.len() {
                if check_budget(ops, self.edge_ops) {
                    return (ops, true);
                }
                if self.lcomp(u) {
                    ops += 1;
                    progress = true;
                }
            }
            for u in 0..self.verts.len() {
                if !self.is_interior(u) || is_pauli_phase(self.verts[u].phase, self.tol).is_none() {
                    continue;
                }
                if check_budget(ops, self.edge_ops) {
                    return (ops, true);
                }
                let partner = self.verts[u].neighbors.iter().copied().find(|&v| {
                    self.is_interior(v) && is_pauli_phase(self.verts[v].phase, self.tol).is_some()
                });
                if let Some(v) = partner
                    && self.pivot(u, v)
                {
                    ops += 1;
                    progress = true;
                }
            }
            if self.reduce_gadgets() {
                ops += 1;
                continue;
            }
            let mut did_pg = false;
            for u in 0..self.verts.len() {
                if !self.is_interior(u) || is_pauli_phase(self.verts[u].phase, self.tol).is_none() {
                    continue;
                }
                if check_budget(ops, self.edge_ops) {
                    return (ops, true);
                }
                let is_gadget_root = self.verts[u]
                    .neighbors
                    .iter()
                    .any(|&w| self.is_interior(w) && self.verts[w].neighbors.len() == 1);
                if is_gadget_root {
                    continue;
                }
                let partner = self.verts[u].neighbors.iter().copied().find(|&v| {
                    self.is_interior(v)
                        && clifford_quarter(self.verts[v].phase, self.tol).is_none()
                        && self.verts[v].neighbors.len() > 1
                });
                if let Some(v) = partner
                    && self.pivot_gadget(u, v)
                {
                    ops += 1;
                    progress = true;
                    did_pg = true;
                }
            }
            if did_pg {
                let _ = self.reduce_gadgets();
                continue;
            }
            for u in 0..self.verts.len() {
                if !self.is_interior(u)
                    || self.verts[u].from_boundary
                    || is_pauli_phase(self.verts[u].phase, self.tol).is_none()
                {
                    continue;
                }
                if check_budget(ops, self.edge_ops) {
                    return (ops, true);
                }
                let is_gadget_root = self.verts[u]
                    .neighbors
                    .iter()
                    .any(|&w| self.is_interior(w) && self.verts[w].neighbors.len() == 1);
                if is_gadget_root {
                    continue;
                }
                let partner = self.verts[u].neighbors.iter().copied().find(|&b| {
                    self.verts[b].alive
                        && !self.verts[b].is_boundary
                        && self.has_boundary_neighbor(b)
                        && clifford_quarter(self.verts[b].phase, self.tol).is_none()
                });
                if let Some(b) = partner
                    && self.pivot_boundary(u, b)
                {
                    ops += 1;
                    progress = true;
                }
            }
            if !progress {
                break;
            }
        }
        (ops, false)
    }
}

fn push_z(
    g: &mut ZxGraph,
    cur_v: &mut [usize],
    cur_h: &mut [bool],
    q: usize,
    angle: f64,
    var: Option<PhaseVar>,
) {
    if !cur_h[q] {
        g.absorb_phase(cur_v[q], angle, var);
    } else {
        let w = g.add_vertex(false, angle, var);
        g.toggle_edge(cur_v[q], w);
        cur_v[q] = w;
        cur_h[q] = false;
    }
}

fn ensure_no_h(g: &mut ZxGraph, cur_v: &mut [usize], cur_h: &mut [bool], q: usize) {
    if cur_h[q] {
        let w = g.add_vertex(false, 0.0, None);
        g.toggle_edge(cur_v[q], w);
        cur_v[q] = w;
        cur_h[q] = false;
    }
}

fn emit_z_rotation(out: &mut Circuit, targets: &[usize], a: f64, tol: f64, as_phase: bool) {
    if let Some(q) = clifford_quarter(a, tol) {
        match q {
            0 => {}
            1 => out.add_gate(Gate::S, targets),
            2 => out.add_gate(Gate::Z, targets),
            3 => out.add_gate(Gate::Sdg, targets),
            _ => unreachable!(),
        }
    } else if (a - FRAC_PI_4).abs() <= tol {
        out.add_gate(Gate::T, targets);
    } else if (a + FRAC_PI_4).abs() <= tol {
        out.add_gate(Gate::Tdg, targets);
    } else if (a - 3.0 * FRAC_PI_4).abs() <= tol {
        out.add_gate(Gate::Z, targets);
        out.add_gate(Gate::Tdg, targets);
    } else if (a + 3.0 * FRAC_PI_4).abs() <= tol {
        out.add_gate(Gate::Z, targets);
        out.add_gate(Gate::T, targets);
    } else if as_phase {
        out.add_gate(Gate::P(a), targets);
    } else {
        out.add_gate(Gate::Rz(a), targets);
    }
}

pub(super) fn zx_phase_teleport(
    circuit: &Circuit,
    options: &ZxTeleportOptions,
) -> Result<(Circuit, ZxTeleportReport)> {
    zx_phase_teleport_bounded(circuit, options, usize::MAX, usize::MAX)
}

/// Run deterministic bounded ZX phase teleportation capping both edge toggle operations
/// and initial vertex count so automatic routing stays under a millisecond and reproducible.
pub(crate) fn zx_phase_teleport_bounded(
    circuit: &Circuit,
    options: &ZxTeleportOptions,
    max_edge_ops: usize,
    max_verts: usize,
) -> Result<(Circuit, ZxTeleportReport)> {
    if !options.angle_tolerance.is_finite() || options.angle_tolerance <= 0.0 {
        return Err(PrismError::InvalidParameter {
            message: "angle_tolerance must be finite and positive".into(),
        });
    }
    let tol = options.angle_tolerance;
    let (non_clifford_before, t_count_before) = count_non_clifford_and_t(circuit, tol);

    let n = circuit.num_qubits;
    let mut g = ZxGraph::new(circuit.instructions.len(), tol);
    let mut kinds: Vec<Option<PhaseGateKind>> = vec![None; circuit.instructions.len()];

    let mut cur_v = vec![0usize; n];
    let mut cur_h = vec![false; n];
    for slot in &mut cur_v {
        let inp = g.add_vertex(true, 0.0, None);
        let init = g.add_vertex(false, 0.0, None);
        g.toggle_edge(inp, init);
        *slot = init;
    }

    let mut saw_measure = false;
    for (idx, inst) in circuit.instructions.iter().enumerate() {
        if g.verts.len() > max_verts {
            return Err(PrismError::InvalidParameter {
                message: "zx_phase_teleport vertex cap exceeded".into(),
            });
        }
        match inst {
            Instruction::Measure { .. } => {
                saw_measure = true;
                continue;
            }
            Instruction::Barrier { .. } => continue,
            Instruction::Gate { .. } if saw_measure => {
                return Err(PrismError::InvalidParameter {
                    message: "zx_phase_teleport does not support gates after measurement".into(),
                });
            }
            Instruction::Gate { gate, targets } => match *gate {
                Gate::Rz(a) | Gate::P(a) | Gate::Rx(a) | Gate::Ry(a) | Gate::Rzz(a)
                    if !a.is_finite() =>
                {
                    return Err(PrismError::InvalidParameter {
                        message: "zx_phase_teleport encountered non-finite rotation angle".into(),
                    });
                }
                Gate::Id => {}
                Gate::H => {
                    cur_h[targets[0]] = !cur_h[targets[0]];
                }
                Gate::Z => push_z(&mut g, &mut cur_v, &mut cur_h, targets[0], PI, None),
                Gate::S => push_z(&mut g, &mut cur_v, &mut cur_h, targets[0], FRAC_PI_2, None),
                Gate::Sdg => push_z(&mut g, &mut cur_v, &mut cur_h, targets[0], -FRAC_PI_2, None),
                Gate::X => {
                    let q = targets[0];
                    cur_h[q] = !cur_h[q];
                    push_z(&mut g, &mut cur_v, &mut cur_h, q, PI, None);
                    cur_h[q] = !cur_h[q];
                }
                Gate::Y => {
                    let q = targets[0];
                    push_z(&mut g, &mut cur_v, &mut cur_h, q, PI, None);
                    cur_h[q] = !cur_h[q];
                    push_z(&mut g, &mut cur_v, &mut cur_h, q, PI, None);
                    cur_h[q] = !cur_h[q];
                }
                Gate::SX => {
                    let q = targets[0];
                    cur_h[q] = !cur_h[q];
                    push_z(&mut g, &mut cur_v, &mut cur_h, q, FRAC_PI_2, None);
                    cur_h[q] = !cur_h[q];
                }
                Gate::SXdg => {
                    let q = targets[0];
                    cur_h[q] = !cur_h[q];
                    push_z(&mut g, &mut cur_v, &mut cur_h, q, -FRAC_PI_2, None);
                    cur_h[q] = !cur_h[q];
                }
                Gate::T => {
                    g.angles[idx] = Some(FRAC_PI_4);
                    kinds[idx] = Some(PhaseGateKind::Rz);
                    push_z(
                        &mut g,
                        &mut cur_v,
                        &mut cur_h,
                        targets[0],
                        FRAC_PI_4,
                        Some(PhaseVar {
                            gate_idx: idx,
                            sign: 1,
                        }),
                    );
                }
                Gate::Tdg => {
                    g.angles[idx] = Some(-FRAC_PI_4);
                    kinds[idx] = Some(PhaseGateKind::Rz);
                    push_z(
                        &mut g,
                        &mut cur_v,
                        &mut cur_h,
                        targets[0],
                        -FRAC_PI_4,
                        Some(PhaseVar {
                            gate_idx: idx,
                            sign: 1,
                        }),
                    );
                }
                Gate::Rz(a) | Gate::P(a) => {
                    let kind = if matches!(gate, Gate::P(_)) {
                        PhaseGateKind::Phase
                    } else {
                        PhaseGateKind::Rz
                    };
                    if clifford_quarter(a, tol).is_some() {
                        push_z(&mut g, &mut cur_v, &mut cur_h, targets[0], a, None);
                    } else {
                        g.angles[idx] = Some(wrap_angle(a, tol));
                        kinds[idx] = Some(kind);
                        push_z(
                            &mut g,
                            &mut cur_v,
                            &mut cur_h,
                            targets[0],
                            a,
                            Some(PhaseVar {
                                gate_idx: idx,
                                sign: 1,
                            }),
                        );
                    }
                }
                Gate::Rx(a) => {
                    let q = targets[0];
                    cur_h[q] = !cur_h[q];
                    if clifford_quarter(a, tol).is_some() {
                        push_z(&mut g, &mut cur_v, &mut cur_h, q, a, None);
                    } else {
                        g.angles[idx] = Some(wrap_angle(a, tol));
                        kinds[idx] = Some(PhaseGateKind::Rx);
                        push_z(
                            &mut g,
                            &mut cur_v,
                            &mut cur_h,
                            q,
                            a,
                            Some(PhaseVar {
                                gate_idx: idx,
                                sign: 1,
                            }),
                        );
                    }
                    cur_h[q] = !cur_h[q];
                }
                Gate::Ry(a) => {
                    let q = targets[0];
                    push_z(&mut g, &mut cur_v, &mut cur_h, q, -FRAC_PI_2, None);
                    cur_h[q] = !cur_h[q];
                    if clifford_quarter(a, tol).is_some() {
                        push_z(&mut g, &mut cur_v, &mut cur_h, q, a, None);
                    } else {
                        g.angles[idx] = Some(wrap_angle(a, tol));
                        kinds[idx] = Some(PhaseGateKind::Ry);
                        push_z(
                            &mut g,
                            &mut cur_v,
                            &mut cur_h,
                            q,
                            a,
                            Some(PhaseVar {
                                gate_idx: idx,
                                sign: 1,
                            }),
                        );
                    }
                    cur_h[q] = !cur_h[q];
                    push_z(&mut g, &mut cur_v, &mut cur_h, q, FRAC_PI_2, None);
                }
                Gate::Cz => {
                    let (a, b) = (targets[0], targets[1]);
                    ensure_no_h(&mut g, &mut cur_v, &mut cur_h, a);
                    ensure_no_h(&mut g, &mut cur_v, &mut cur_h, b);
                    g.toggle_edge(cur_v[a], cur_v[b]);
                }
                Gate::Cx => {
                    let (c, t) = (targets[0], targets[1]);
                    cur_h[t] = !cur_h[t];
                    ensure_no_h(&mut g, &mut cur_v, &mut cur_h, c);
                    ensure_no_h(&mut g, &mut cur_v, &mut cur_h, t);
                    g.toggle_edge(cur_v[c], cur_v[t]);
                    cur_h[t] = !cur_h[t];
                }
                Gate::Swap => {
                    let (a, b) = (targets[0], targets[1]);
                    cur_v.swap(a, b);
                    cur_h.swap(a, b);
                }
                Gate::Rzz(a) => {
                    let (c, t) = (targets[0], targets[1]);
                    cur_h[t] = !cur_h[t];
                    ensure_no_h(&mut g, &mut cur_v, &mut cur_h, c);
                    ensure_no_h(&mut g, &mut cur_v, &mut cur_h, t);
                    g.toggle_edge(cur_v[c], cur_v[t]);
                    cur_h[t] = !cur_h[t];

                    if clifford_quarter(a, tol).is_some() {
                        push_z(&mut g, &mut cur_v, &mut cur_h, t, a, None);
                    } else {
                        g.angles[idx] = Some(wrap_angle(a, tol));
                        kinds[idx] = Some(PhaseGateKind::Rzz);
                        push_z(
                            &mut g,
                            &mut cur_v,
                            &mut cur_h,
                            t,
                            a,
                            Some(PhaseVar {
                                gate_idx: idx,
                                sign: 1,
                            }),
                        );
                    }

                    cur_h[t] = !cur_h[t];
                    ensure_no_h(&mut g, &mut cur_v, &mut cur_h, c);
                    ensure_no_h(&mut g, &mut cur_v, &mut cur_h, t);
                    g.toggle_edge(cur_v[c], cur_v[t]);
                    cur_h[t] = !cur_h[t];
                }
                Gate::Cu(_)
                | Gate::Mcu(_)
                | Gate::Fused(_)
                | Gate::BatchPhase(_)
                | Gate::BatchRzz(_)
                | Gate::DiagonalBatch(_)
                | Gate::MultiFused(_)
                | Gate::Fused2q(_)
                | Gate::Multi2q(_)
                | Gate::QftBlock { .. }
                | Gate::PauliRot(_)
                | Gate::MultiPauliRot(_)
                | Gate::Unitary(_) => {
                    return Err(PrismError::InvalidParameter {
                        message: format!(
                            "zx_phase_teleport encountered unsupported gate: {gate:?}"
                        ),
                    });
                }
            },
            _ => {
                return Err(PrismError::InvalidParameter {
                    message: "zx_phase_teleport supports unitary gates and terminal measurements"
                        .into(),
                });
            }
        }
    }

    for q in 0..n {
        let out = g.add_vertex(true, 0.0, None);
        if cur_h[q] {
            let w = g.add_vertex(false, 0.0, None);
            g.toggle_edge(cur_v[q], w);
            g.toggle_edge(w, out);
        } else if g.has_boundary_neighbor(cur_v[q]) {
            let w1 = g.add_vertex(false, 0.0, None);
            let w2 = g.add_vertex(false, 0.0, None);
            g.toggle_edge(cur_v[q], w1);
            g.toggle_edge(w1, w2);
            g.toggle_edge(w2, out);
        } else {
            g.toggle_edge(cur_v[q], out);
        }
    }

    g.edge_ops = 0;
    let (graph_ops, budget_reached) = g.simplify(options.max_millis, options.max_ops, max_edge_ops);

    let mut out_circ = Circuit::new(circuit.num_qubits, circuit.num_classical_bits);
    for (idx, inst) in circuit.instructions.iter().enumerate() {
        let Some(new_a) = g.angles[idx] else {
            out_circ.instructions.push(inst.clone());
            continue;
        };
        let Instruction::Gate { targets, .. } = inst else {
            unreachable!()
        };
        let a = wrap_angle(new_a, tol);
        match kinds[idx].unwrap() {
            PhaseGateKind::Rz => emit_z_rotation(&mut out_circ, targets, a, tol, false),
            PhaseGateKind::Phase => emit_z_rotation(&mut out_circ, targets, a, tol, true),
            PhaseGateKind::Rx => match clifford_quarter(a, tol) {
                Some(0) => {}
                Some(1) => out_circ.add_gate(Gate::SX, targets),
                Some(2) => out_circ.add_gate(Gate::X, targets),
                Some(3) => out_circ.add_gate(Gate::SXdg, targets),
                _ => out_circ.add_gate(Gate::Rx(a), targets),
            },
            PhaseGateKind::Ry => match clifford_quarter(a, tol) {
                Some(0) => {}
                Some(1) => {
                    out_circ.add_gate(Gate::Z, targets);
                    out_circ.add_gate(Gate::H, targets);
                }
                Some(2) => out_circ.add_gate(Gate::Y, targets),
                Some(3) => {
                    out_circ.add_gate(Gate::H, targets);
                    out_circ.add_gate(Gate::Z, targets);
                }
                _ => out_circ.add_gate(Gate::Ry(a), targets),
            },
            PhaseGateKind::Rzz => match clifford_quarter(a, tol) {
                Some(0) => {}
                Some(1) => {
                    out_circ.add_gate(Gate::Cx, targets);
                    out_circ.add_gate(Gate::S, &[targets[1]]);
                    out_circ.add_gate(Gate::Cx, targets);
                }
                Some(2) => {
                    out_circ.add_gate(Gate::Z, &[targets[0]]);
                    out_circ.add_gate(Gate::Z, &[targets[1]]);
                }
                Some(3) => {
                    out_circ.add_gate(Gate::Cx, targets);
                    out_circ.add_gate(Gate::Sdg, &[targets[1]]);
                    out_circ.add_gate(Gate::Cx, targets);
                }
                _ => out_circ.add_gate(Gate::Rzz(a), targets),
            },
        }
    }

    let (non_clifford_after, t_count_after) = count_non_clifford_and_t(&out_circ, tol);
    let report = ZxTeleportReport {
        non_clifford_before,
        non_clifford_after,
        t_count_before,
        t_count_after,
        teleports: g.teleports,
        graph_ops,
        budget_reached,
    };
    Ok((out_circ, report))
}

#[cfg(test)]
mod tests;
