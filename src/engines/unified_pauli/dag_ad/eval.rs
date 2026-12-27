//! Forward and reverse sweeps over a compiled arena.

use super::*;

impl PauliDagAd {
    /// Add the gradient at `values`, or at the template angles, into `grad` and return
    /// `<H>`.
    pub(in crate::engines::unified_pauli) fn accumulate(
        &self,
        values: Option<&[f64]>,
        grad: &mut [f64],
        scratch: &mut DagScratch,
    ) -> f64 {
        self.sweep(
            |_, last, template_angle| match values {
                Some(v) => (last.scale * v[last.slot as usize] + last.offset).sin_cos(),
                None => template_angle.sin_cos(),
            },
            grad,
            scratch,
        )
    }

    /// Both passes. `sin_cos` receives each rotation's step, its last link and its template
    /// angle.
    #[inline(always)]
    fn sweep(
        &self,
        sin_cos: impl Fn(usize, RotLink, f64) -> (f64, f64),
        grad: &mut [f64],
        scratch: &mut DagScratch,
    ) -> f64 {
        if self.num_slots == 0 || self.readout.is_empty() {
            return self.const_offset;
        }

        let DagScratch { vals, adj, trig } = scratch;
        vals.clear();
        vals.resize(self.num_slots, 0.0);
        vals[CONST_SLOT as usize] = 1.0;

        trig.clear();

        for (t, step) in self.steps.iter().enumerate() {
            match *step {
                DagStep::Static {
                    edge_start,
                    edge_end,
                } => {
                    for e in &self.static_edges[edge_start as usize..edge_end as usize] {
                        vals[e.dst as usize] += e.coeff * vals[e.src as usize];
                    }
                }
                DagStep::Rot {
                    link_end,
                    template_angle,
                    cos_start,
                    cos_end,
                    sin_pos_start,
                    sin_pos_end,
                    sin_neg_start,
                    sin_neg_end,
                    ..
                } => {
                    let last = self.rot_links[(link_end - 1) as usize];
                    let (s, c) = sin_cos(t, last, template_angle);
                    trig.push((s, c));
                    for e in &self.cos_edges[cos_start as usize..cos_end as usize] {
                        vals[e.dst as usize] += c * vals[e.src as usize];
                    }
                    for e in &self.sin_pos_edges[sin_pos_start as usize..sin_pos_end as usize] {
                        vals[e.dst as usize] += s * vals[e.src as usize];
                    }
                    for e in &self.sin_neg_edges[sin_neg_start as usize..sin_neg_end as usize] {
                        vals[e.dst as usize] -= s * vals[e.src as usize];
                    }
                }
            }
        }

        let mut value = self.const_offset;
        adj.clear();
        adj.resize(self.num_slots, 0.0);
        for &(slot, w) in &self.readout {
            value += w * vals[slot as usize];
            adj[slot as usize] += w;
        }

        let mut trig_idx = trig.len();
        for step in self.steps.iter().rev() {
            match *step {
                DagStep::Static {
                    edge_start,
                    edge_end,
                } => {
                    for e in &self.static_edges[edge_start as usize..edge_end as usize] {
                        adj[e.src as usize] += e.coeff * adj[e.dst as usize];
                    }
                }
                DagStep::Rot {
                    link_start,
                    link_end,
                    cos_start,
                    cos_end,
                    sin_pos_start,
                    sin_pos_end,
                    sin_neg_start,
                    sin_neg_end,
                    ..
                } => {
                    trig_idx -= 1;
                    let (s, c) = trig[trig_idx];
                    let mut d_cos = 0.0_f64;
                    let mut d_sin = 0.0_f64;
                    for e in &self.cos_edges[cos_start as usize..cos_end as usize] {
                        let a = adj[e.dst as usize];
                        adj[e.src as usize] += c * a;
                        d_cos += vals[e.src as usize] * a;
                    }
                    for e in &self.sin_pos_edges[sin_pos_start as usize..sin_pos_end as usize] {
                        let a = adj[e.dst as usize];
                        adj[e.src as usize] += s * a;
                        d_sin += vals[e.src as usize] * a;
                    }
                    for e in &self.sin_neg_edges[sin_neg_start as usize..sin_neg_end as usize] {
                        let a = adj[e.dst as usize];
                        adj[e.src as usize] -= s * a;
                        d_sin -= vals[e.src as usize] * a;
                    }
                    let d_theta = d_sin * c - d_cos * s;
                    for link in &self.rot_links[link_start as usize..link_end as usize] {
                        grad[link.slot as usize] += link.scale * d_theta;
                    }
                }
            }
        }

        value
    }
}

/// Value and adjoint buffers one evaluation fills, reused across arenas.
#[derive(Default)]
pub(in crate::engines::unified_pauli) struct DagScratch {
    vals: Vec<f64>,
    adj: Vec<f64>,
    trig: Vec<(f64, f64)>,
}

/// Whether evaluations reading `edges` edges in all are worth waking the workers for.
#[cfg(feature = "parallel")]
pub(in crate::engines::unified_pauli) fn splits_evaluations(count: usize, edges: usize) -> bool {
    const MIN_EDGE_VISITS: usize = 1 << 17;
    count > 1 && count.saturating_mul(edges) >= MIN_EDGE_VISITS
}

/// Bindings one [`ValueProgram`] pass evaluates side by side.
pub(in crate::engines::unified_pauli) const LANES: usize = 8;

/// One value per binding of a pass.
pub(in crate::engines::unified_pauli) type Lanes<const L: usize> = [f64; L];

/// Distinct angles of a set of programs, so each sine and cosine is taken once per
/// binding however many rotations and observables read it.
#[derive(Clone, Debug, Default)]
pub(in crate::engines::unified_pauli) struct TrigTable {
    /// Slot, scale and offset of each angle.
    recipes: Vec<RotLink>,
    index: FxHashMap<(u32, u64, u64), u32>,
}

impl TrigTable {
    fn intern(&mut self, link: RotLink) -> u32 {
        let key = (link.slot, link.scale.to_bits(), link.offset.to_bits());
        *self.index.entry(key).or_insert_with(|| {
            self.recipes.push(link);
            self.recipes.len() as u32 - 1
        })
    }

    pub(in crate::engines::unified_pauli) fn len(&self) -> usize {
        self.recipes.len()
    }

    /// Sines and cosines at `bindings`, at most `L` of them; later lanes repeat the first.
    pub(in crate::engines::unified_pauli) fn fill<const L: usize>(
        &self,
        bindings: &[&[f64]],
        out: &mut Vec<[Lanes<L>; 2]>,
    ) {
        out.clear();
        out.extend(self.recipes.iter().map(|link| {
            let mut sin = [0.0; L];
            let mut cos = [0.0; L];
            for (lane, (sin, cos)) in sin.iter_mut().zip(&mut cos).enumerate() {
                let values = bindings.get(lane).unwrap_or(&bindings[0]);
                let angle = link.scale * values[link.slot as usize] + link.offset;
                (*sin, *cos) = angle.sin_cos();
            }
            [sin, cos]
        }));
    }
}

/// One step of a [`ValueProgram`]: ends into its flat arrays, each starting where the step
/// before stopped.
#[derive(Clone, Copy, Debug)]
struct ValueStep {
    /// Registers to clear: new ones no cosine edge sets.
    births: u32,
    fixed: u32,
    cos: u32,
    sin_pos: u32,
    sin_neg: u32,
    /// Row of the [`TrigTable`], unread by a step of fixed edges.
    angle: u32,
}

/// Forward sweep of an arena over registers reused once the last edge reading them has run,
/// for evaluations that need no gradient.
#[derive(Clone, Debug)]
pub(in crate::engines::unified_pauli) struct ValueProgram {
    registers: usize,
    const_offset: f64,
    readout: Vec<(u32, f64)>,
    steps: Vec<ValueStep>,
    births: Vec<u32>,
    fixed: Vec<StaticEdge>,
    cos: Vec<RotEdge>,
    sin_pos: Vec<RotEdge>,
    sin_neg: Vec<RotEdge>,
}

impl ValueProgram {
    pub(in crate::engines::unified_pauli) fn new(dag: &PauliDagAd, trig: &mut TrigTable) -> Self {
        let mut last_read = vec![0u32; dag.num_slots.max(1)];
        for (t, step) in dag.steps.iter().enumerate() {
            dag.for_each_edge(step, |_, src| last_read[src as usize] = t as u32);
        }
        for &(slot, _) in &dag.readout {
            last_read[slot as usize] = u32::MAX;
        }

        let mut program = Self {
            registers: 1,
            const_offset: dag.const_offset,
            readout: Vec::new(),
            steps: Vec::with_capacity(dag.steps.len()),
            births: Vec::new(),
            fixed: Vec::with_capacity(dag.static_edges.len()),
            cos: Vec::with_capacity(dag.cos_edges.len()),
            sin_pos: Vec::with_capacity(dag.sin_pos_edges.len()),
            sin_neg: Vec::with_capacity(dag.sin_neg_edges.len()),
        };
        let mut register = vec![u32::MAX; dag.num_slots.max(1)];
        register[CONST_SLOT as usize] = CONST_SLOT;
        // The constant never frees its register.
        last_read[CONST_SLOT as usize] = u32::MAX;
        let mut free: Vec<u32> = Vec::new();
        let mut retired = Vec::new();
        for (t, step) in dag.steps.iter().enumerate() {
            let mut cos_left = match *step {
                DagStep::Rot {
                    cos_start, cos_end, ..
                } => cos_end - cos_start,
                DagStep::Static { .. } => 0,
            };
            // Registers read last here return to the pool only after the step, so no
            // destination shares one with a source.
            dag.for_each_edge(step, |dst, src| {
                let is_cos = cos_left > 0;
                cos_left = cos_left.saturating_sub(1);
                debug_assert!(
                    !is_cos || register[dst as usize] == u32::MAX,
                    "a rotation writes new nodes, with one cosine edge each at most"
                );
                if register[dst as usize] == u32::MAX {
                    let r = free.pop().unwrap_or_else(|| {
                        program.registers += 1;
                        program.registers as u32 - 1
                    });
                    register[dst as usize] = r;
                    if !is_cos {
                        program.births.push(r);
                    }
                }
                if last_read[src as usize] == t as u32 {
                    last_read[src as usize] = u32::MAX;
                    retired.push(register[src as usize]);
                }
            });
            let map = |e: &RotEdge| RotEdge {
                dst: register[e.dst as usize],
                src: register[e.src as usize],
            };
            let mut angle = 0;
            match *step {
                DagStep::Static {
                    edge_start,
                    edge_end,
                } => program.fixed.extend(
                    dag.static_edges[edge_start as usize..edge_end as usize]
                        .iter()
                        .map(|e| StaticEdge {
                            dst: register[e.dst as usize],
                            src: register[e.src as usize],
                            coeff: e.coeff,
                        }),
                ),
                DagStep::Rot {
                    link_end,
                    cos_start,
                    cos_end,
                    sin_pos_start,
                    sin_pos_end,
                    sin_neg_start,
                    sin_neg_end,
                    ..
                } => {
                    angle = trig.intern(dag.rot_links[link_end as usize - 1]);
                    let (cos, pos, neg) = (
                        cos_start as usize..cos_end as usize,
                        sin_pos_start as usize..sin_pos_end as usize,
                        sin_neg_start as usize..sin_neg_end as usize,
                    );
                    program.cos.extend(dag.cos_edges[cos].iter().map(map));
                    program
                        .sin_pos
                        .extend(dag.sin_pos_edges[pos].iter().map(map));
                    program
                        .sin_neg
                        .extend(dag.sin_neg_edges[neg].iter().map(map));
                }
            }
            free.append(&mut retired);
            program.steps.push(ValueStep {
                births: program.births.len() as u32,
                fixed: program.fixed.len() as u32,
                cos: program.cos.len() as u32,
                sin_pos: program.sin_pos.len() as u32,
                sin_neg: program.sin_neg.len() as u32,
                angle,
            });
        }
        program.readout = dag
            .readout
            .iter()
            .map(|&(slot, w)| (register[slot as usize], w))
            .collect();
        program
    }

    pub(in crate::engines::unified_pauli) fn registers(&self) -> usize {
        self.registers
    }

    pub(in crate::engines::unified_pauli) fn heap_bytes(&self) -> usize {
        size_of_val(self.readout.as_slice())
            + size_of_val(self.steps.as_slice())
            + size_of_val(self.births.as_slice())
            + size_of_val(self.fixed.as_slice())
            + (self.cos.len() + self.sin_pos.len() + self.sin_neg.len()) * size_of::<RotEdge>()
    }

    /// Add the gradient of `dag`, the arena this was built from, into `grad` and return
    /// `<H>`, reading the sines and cosines from `trig`.
    pub(in crate::engines::unified_pauli) fn accumulate(
        &self,
        dag: &PauliDagAd,
        trig: &[[Lanes<1>; 2]],
        grad: &mut [f64],
        scratch: &mut DagScratch,
    ) -> f64 {
        dag.sweep(
            |t, _, _| {
                let [[sin], [cos]] = trig[self.steps[t].angle as usize];
                (sin, cos)
            },
            grad,
            scratch,
        )
    }

    /// `<H>` per lane. `registers` grows to the program's size and is not read first.
    pub(in crate::engines::unified_pauli) fn run<const L: usize>(
        &self,
        trig: &[[Lanes<L>; 2]],
        registers: &mut Vec<Lanes<L>>,
        total: &mut Lanes<L>,
    ) {
        if registers.len() < self.registers {
            registers.resize(self.registers, [0.0; L]);
        }
        let regs = &mut registers[..self.registers];
        regs[CONST_SLOT as usize] = [1.0; L];
        let mut from = ValueStep {
            births: 0,
            fixed: 0,
            cos: 0,
            sin_pos: 0,
            sin_neg: 0,
            angle: 0,
        };
        for &to in &self.steps {
            for &r in &self.births[from.births as usize..to.births as usize] {
                regs[r as usize] = [0.0; L];
            }
            for e in &self.fixed[from.fixed as usize..to.fixed as usize] {
                add_scaled(regs, e.dst, e.src, &[e.coeff; L]);
            }
            if to.cos > from.cos || to.sin_pos > from.sin_pos || to.sin_neg > from.sin_neg {
                let [sin, cos] = &trig[to.angle as usize];
                let minus_sin = sin.map(|s| -s);
                for e in &self.cos[from.cos as usize..to.cos as usize] {
                    let src = regs[e.src as usize];
                    regs[e.dst as usize] = std::array::from_fn(|lane| cos[lane] * src[lane]);
                }
                for (edges, factor) in [
                    (
                        &self.sin_pos[from.sin_pos as usize..to.sin_pos as usize],
                        sin,
                    ),
                    (
                        &self.sin_neg[from.sin_neg as usize..to.sin_neg as usize],
                        &minus_sin,
                    ),
                ] {
                    for e in edges {
                        add_scaled(regs, e.dst, e.src, factor);
                    }
                }
            }
            from = to;
        }
        for (lane, sum) in total.iter_mut().enumerate() {
            *sum += self.const_offset;
            for &(r, w) in &self.readout {
                *sum += w * regs[r as usize][lane];
            }
        }
    }
}

#[inline(always)]
fn add_scaled<const L: usize>(regs: &mut [Lanes<L>], dst: u32, src: u32, factor: &Lanes<L>) {
    let from = regs[src as usize];
    let to = &mut regs[dst as usize];
    for lane in 0..L {
        to[lane] += factor[lane] * from[lane];
    }
}

impl PauliDagAd {
    /// Call `visit(dst, src)` on every edge of `step`.
    fn for_each_edge(&self, step: &DagStep, mut visit: impl FnMut(u32, u32)) {
        match *step {
            DagStep::Static {
                edge_start,
                edge_end,
            } => {
                for e in &self.static_edges[edge_start as usize..edge_end as usize] {
                    visit(e.dst, e.src);
                }
            }
            DagStep::Rot {
                cos_start,
                cos_end,
                sin_pos_start,
                sin_pos_end,
                sin_neg_start,
                sin_neg_end,
                ..
            } => {
                for e in self.cos_edges[cos_start as usize..cos_end as usize]
                    .iter()
                    .chain(&self.sin_pos_edges[sin_pos_start as usize..sin_pos_end as usize])
                    .chain(&self.sin_neg_edges[sin_neg_start as usize..sin_neg_end as usize])
                {
                    visit(e.dst, e.src);
                }
            }
        }
    }

    pub(in crate::engines::unified_pauli) fn num_nodes(&self) -> usize {
        self.num_slots
    }

    pub(in crate::engines::unified_pauli) fn num_edges(&self) -> usize {
        self.static_edges.len()
            + self.cos_edges.len()
            + self.sin_pos_edges.len()
            + self.sin_neg_edges.len()
    }
    pub(in crate::engines::unified_pauli) fn heap_bytes(&self) -> usize {
        size_of_val(self.readout.as_slice())
            + size_of_val(self.steps.as_slice())
            + size_of_val(self.rot_links.as_slice())
            + size_of_val(self.static_edges.as_slice())
            + (self.num_edges() - self.static_edges.len()) * size_of::<RotEdge>()
    }
}
