use crate::circuit::{
    Circuit, ClassicalCondition, Instruction, SmallVec, collect_body_condition_bits,
    for_each_measure,
};
use crate::gates::Gate;

pub(super) struct PlacedOp {
    pub(super) label: String,
    pub(super) qubits: SmallVec<[usize; 4]>,
    pub(super) kind: OpKind,
    pub(super) gate: Option<Gate>,
}

pub(super) enum OpKind {
    Single,
    Controlled { controls: Vec<usize>, target: usize },
    TwoQubit,
    Swap,
    Barrier,
    Save,
    Measure { cbit: usize },
    Reset,
    Conditional(Box<Guard>),
    MultiFused,
}

pub(super) struct Guard {
    pub(super) condition: ClassicalCondition,
    /// Distinct wires in ascending order, independent of the predicate's term order.
    pub(super) cbits: SmallVec<[usize; 2]>,
}

impl OpKind {
    fn conditional(condition: &ClassicalCondition) -> Self {
        let mut cbits = SmallVec::new();
        condition.for_each_bit(|bit| cbits.push(bit));
        if matches!(condition, ClassicalCondition::Parity { .. }) {
            cbits.sort_unstable();
            cbits.dedup();
        }
        Self::Conditional(Box::new(Guard {
            condition: condition.clone(),
            cbits,
        }))
    }
}

fn classify_op(gate: &Gate, targets: &[usize]) -> OpKind {
    match gate {
        Gate::Cx | Gate::Cz | Gate::Cu(_) => OpKind::Controlled {
            controls: vec![targets[0]],
            target: targets[1],
        },
        Gate::Mcu(data) => {
            let nc = data.num_controls as usize;
            OpKind::Controlled {
                controls: targets[..nc].to_vec(),
                target: targets[nc],
            }
        }
        Gate::Swap => OpKind::Swap,
        Gate::Rzz(_)
        | Gate::Fused2q(_)
        | Gate::BatchRzz(_)
        | Gate::DiagonalBatch(_)
        | Gate::Multi2q(_)
        | Gate::PauliRot(_)
        | Gate::MultiPauliRot(_)
        | Gate::Unitary(_) => OpKind::TwoQubit,
        Gate::BatchPhase(_) => OpKind::Controlled {
            controls: vec![targets[0]],
            target: *targets.last().unwrap(),
        },
        Gate::MultiFused(_) => OpKind::MultiFused,
        Gate::Id
        | Gate::X
        | Gate::Y
        | Gate::Z
        | Gate::H
        | Gate::S
        | Gate::Sdg
        | Gate::T
        | Gate::Tdg
        | Gate::SX
        | Gate::SXdg
        | Gate::Rx(_)
        | Gate::Ry(_)
        | Gate::Rz(_)
        | Gate::P(_)
        | Gate::Fused(_)
        | Gate::QftBlock { .. } => OpKind::Single,
    }
}

#[derive(Clone, Default)]
struct BitTiming {
    next_read: usize,
    next_write: usize,
}

fn place_op(moments: &mut Vec<Vec<PlacedOp>>, moment: usize, op: PlacedOp) {
    if moment >= moments.len() {
        moments.resize_with(moment + 1, Vec::new);
    }
    moments[moment].push(op);
}

pub(super) fn assign_moments(circuit: &Circuit) -> Vec<Vec<PlacedOp>> {
    let mut moments: Vec<Vec<PlacedOp>> = Vec::new();
    let mut bits = vec![BitTiming::default(); circuit.num_classical_bits];
    let mut reads = Vec::new();
    let mut writes = Vec::new();

    crate::circuit::for_each_placement(&circuit.instructions, circuit.num_qubits, |inst, mut d| {
        let (label, kind, gate) = match inst {
            Instruction::Gate { gate, targets } => (
                gate.to_string(),
                classify_op(gate, targets),
                Some(gate.clone()),
            ),
            Instruction::Measure { classical_bit, .. } => (
                "M".into(),
                OpKind::Measure {
                    cbit: *classical_bit,
                },
                None,
            ),
            Instruction::Reset { .. } => ("|0⟩".into(), OpKind::Reset, None),
            Instruction::Barrier { .. } => (String::new(), OpKind::Barrier, None),
            Instruction::Save { label, .. } => (label.clone(), OpKind::Save, None),
            Instruction::Conditional {
                condition, gate, ..
            } => (
                gate.to_string(),
                OpKind::conditional(condition),
                Some(gate.clone()),
            ),
            Instruction::Region(region) => (
                format!("if[{}]", region.body().len()),
                OpKind::conditional(region.condition()),
                None,
            ),
        };
        let op = PlacedOp {
            label,
            kind,
            gate,
            qubits: SmallVec::from_slice(inst.qubits()),
        };
        match &op.kind {
            OpKind::Measure { cbit } => writes.push(*cbit),
            OpKind::Conditional(guard) => {
                reads.extend_from_slice(&guard.cbits);
                if let Instruction::Region(region) = inst {
                    collect_body_condition_bits(region.body(), &mut reads);
                    for_each_measure(region.body(), &mut |_, bit| writes.push(bit));
                }
            }
            _ => {}
        }
        for &bit in &reads {
            d = d.max(bits[bit].next_read);
        }
        for &bit in &writes {
            d = d.max(bits[bit].next_write);
        }
        // Readers can share a moment. An overwrite must follow even the latest reader.
        for bit in reads.drain(..) {
            bits[bit].next_write = bits[bit].next_write.max(d + 1);
        }
        for bit in writes.drain(..) {
            bits[bit].next_read = d + 1;
            bits[bit].next_write = d + 1;
        }
        place_op(&mut moments, d, op);
        d
    });
    moments
}

/// Give each moment's barriers a column ahead of its gates, or drop them when hidden.
///
/// Placement synchronizes a barrier's qubits without advancing them, so the next gate
/// on those qubits shares the barrier's moment and would be drawn over it.
pub(super) fn barrier_columns(
    moments: Vec<Vec<PlacedOp>>,
    show_barriers: bool,
) -> Vec<Vec<PlacedOp>> {
    let mut columns = Vec::with_capacity(moments.len());
    for moment in moments {
        let (barriers, ops): (Vec<_>, Vec<_>) = moment.into_iter().partition(PlacedOp::is_boundary);
        if show_barriers && !barriers.is_empty() {
            columns.push(barriers);
        }
        if !ops.is_empty() {
            columns.push(ops);
        }
    }
    columns
}

impl PlacedOp {
    pub(super) fn is_boundary(&self) -> bool {
        matches!(self.kind, OpKind::Barrier | OpKind::Save)
    }

    pub(super) fn target_label(&self) -> &str {
        match self.label.as_str() {
            "CX" => "X",
            "CZ" => "Z",
            "CU" => "U",
            other if other.starts_with("MCU") => "U",
            other => other,
        }
    }
}

pub(super) struct WireRows {
    pub(super) qubits: Vec<usize>,
    pub(super) elided: usize,
    row_for_qubit: Vec<Option<usize>>,
}

impl WireRows {
    pub(super) fn new(
        moments: &[Vec<PlacedOp>],
        num_qubits: usize,
        show_idle: bool,
        limit: Option<usize>,
    ) -> Self {
        let mut active = vec![show_idle; num_qubits];
        if !show_idle {
            for op in moments.iter().flatten() {
                for &q in &op.qubits {
                    active[q] = true;
                }
            }
        }
        let mut qubits = Vec::new();
        let mut row_for_qubit = vec![None; num_qubits];
        let mut elided = 0;
        for q in (0..num_qubits).filter(|&q| active[q]) {
            if limit == Some(qubits.len()) {
                elided += 1;
            } else {
                row_for_qubit[q] = Some(qubits.len());
                qubits.push(q);
            }
        }
        Self {
            qubits,
            elided,
            row_for_qubit,
        }
    }

    pub(super) fn row_of(&self, q: usize) -> Option<usize> {
        self.row_for_qubit[q]
    }

    pub(super) fn rows<'a>(&'a self, op: &'a PlacedOp) -> impl Iterator<Item = usize> + 'a {
        op.qubits.iter().filter_map(|&q| self.row_of(q))
    }

    pub(super) fn visible(&self, op: &PlacedOp) -> bool {
        self.rows(op).next().is_some()
    }

    pub(super) fn span(&self, op: &PlacedOp) -> Option<(usize, usize)> {
        let mut rows = self.rows(op);
        let first = rows.next()?;
        Some(rows.fold((first, first), |(lo, hi), r| (lo.min(r), hi.max(r))))
    }
}

pub(super) struct Heatmap<'a> {
    pub(super) row_bucket: usize,
    pub(super) col_bucket: usize,
    pub(super) grid: Vec<Vec<usize>>,
    pub(super) max_density: usize,
    pub(super) details: Option<Vec<Option<&'a PlacedOp>>>,
}

impl<'a> Heatmap<'a> {
    pub(super) fn new(
        moments: &'a [Vec<PlacedOp>],
        qubits: usize,
        max_rows: usize,
        max_cols: usize,
        detail_limit: usize,
    ) -> Self {
        let col_bucket = moments.len().div_ceil(max_cols);
        let row_bucket = qubits.div_ceil(max_rows);
        let cols = moments.len().div_ceil(col_bucket);
        let rows = qubits.div_ceil(row_bucket);
        let mut grid = vec![vec![0; cols]; rows];
        let mut max_density = 1;
        let mut details = (row_bucket == 1 && col_bucket == 1 && rows * cols < detail_limit)
            .then(|| vec![None; rows * cols]);
        for (m, moment) in moments.iter().enumerate() {
            let col = m / col_bucket;
            for op in moment {
                for &q in &op.qubits {
                    let row = q / row_bucket;
                    grid[row][col] += 1;
                    max_density = max_density.max(grid[row][col]);
                    if let Some(ops) = &mut details {
                        ops[row * cols + col] = Some(op);
                    }
                }
            }
        }
        Self {
            row_bucket,
            col_bucket,
            grid,
            max_density,
            details,
        }
    }
}
