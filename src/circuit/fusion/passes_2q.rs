//! Two-qubit matrix fusion, same-pair block fusion, and tileable-window passes.

use num_complex::Complex64;

use super::super::{Circuit, Instruction, SmallVec, smallvec};
use crate::gates::{
    Gate, MULTI_2Q_HIGH_BUDGET, is_diagonal_2x2, is_diagonal_4x4, kron_2x2, mat_mul_4x4,
    multi_2q_join, swap_qubit_order_4x4,
};

use stage::stages_at;

use super::super::replay::{Place, Tracer};
use crate::pauli::PauliAxis;

use super::*;

/// Absorb pending 1q gates into the following two-qubit gate as a `Gate::Fused2q`.
///
/// Targets CX, CZ, `Fused2q`, and two-qubit `PauliRot`. Below staging, equal-width
/// buffers also absorb into non-diagonal Cu; diagonal Cu stays visible to phase
/// batching. A greedy forward pass absorbs pre-gates; post-gates of one 2q gate
/// become pre-gates of the next, which captures most HEA-style patterns. A 1q gate
/// with no later 2q gate to join folds back into the last `Fused2q` on its qubit,
/// unless that would turn a diagonal block dense. Returns the input when nothing is absorbed.
#[cfg(any(test, feature = "bench-internal"))]
pub(crate) fn fuse_2q_gates<'a>(
    circuit: Cow<'a, Circuit>,
    t: &mut Tracer,
    state_qubits: usize,
) -> Cow<'a, Circuit> {
    fuse_2q_gates_for(circuit, t, state_qubits, true)
}

pub(super) fn fuse_2q_gates_for<'a>(
    circuit: Cow<'a, Circuit>,
    t: &mut Tracer,
    state_qubits: usize,
    batching: bool,
) -> Cow<'a, Circuit> {
    let controlled = if batching {
        state_qubits == circuit.num_qubits
            && state_qubits <= u64::BITS as usize
            && !stages_at(state_qubits, circuit.num_qubits)
    } else {
        true
    };
    fuse_2q_gates_where(circuit, t, controlled, |_| true)
}

/// [`fuse_2q_gates`] absorbing only into the 2q gates at the indices `absorbs` accepts;
/// a 1q run pending before any other 2q gate is emitted in front of it.
pub(super) fn fuse_2q_gates_where<'a>(
    circuit: Cow<'a, Circuit>,
    t: &mut Tracer,
    controlled: bool,
    absorbs: impl Fn(usize) -> bool,
) -> Cow<'a, Circuit> {
    let identity_2x2 = Gate::Id.matrix_2x2();
    let n = circuit.num_qubits;
    let mut pending_1q: Vec<Option<[[Complex64; 2]; 2]>> = vec![None; n];
    let mut srcs: Vec<Vec<(usize, Place)>> = vec![Vec::new(); n];
    let mut last_2q: Vec<Option<usize>> = vec![None; n];
    let mut output: Vec<Instruction> = Vec::with_capacity(circuit.instructions.len());
    let mut changed = false;
    t.begin();

    for (i, inst) in circuit.instructions.iter().enumerate() {
        if let Instruction::Gate { gate, targets } = inst
            && let Some(mat) = gate.try_matrix_2x2()
        {
            let q = targets[0];
            accumulate_1q(&mut pending_1q[q], mat);
            t.note(&mut srcs[q], i, Place::Plain);
            continue;
        }
        match inst {
            Instruction::Gate {
                gate:
                    gate @ (Gate::Cx | Gate::Cz | Gate::Fused2q(_) | Gate::PauliRot(_) | Gate::Cu(_)),
                targets,
            } if gate.num_qubits() == 2
                && match gate {
                    Gate::Cu(matrix) => controlled && !is_diagonal_2x2(matrix),
                    _ => true,
                }
                && absorbs(i) =>
            {
                let q0 = targets[0];
                let q1 = targets[1];
                let pre0 = pending_1q[q0].take();
                let pre1 = pending_1q[q1].take();

                if pre0.is_none() && pre1.is_none() {
                    let at = matches!(gate, Gate::Fused2q(_)).then_some(output.len());
                    last_2q[q0] = at;
                    last_2q[q1] = at;
                    output.push(inst.clone());
                    t.keep(i);
                } else {
                    let m0 = pre0.unwrap_or(identity_2x2);
                    let m1 = pre1.unwrap_or(identity_2x2);
                    let kron = kron_2x2(&m0, &m1);
                    let gate4 = gate.matrix_4x4();
                    let fused = mat_mul_4x4(&gate4, &kron);
                    last_2q[q0] = Some(output.len());
                    last_2q[q1] = Some(output.len());
                    output.push(Instruction::Gate {
                        gate: Gate::Fused2q(Box::new(fused)),
                        targets: smallvec![q0, q1],
                    });
                    if t.on {
                        let mut steps: Vec<(usize, Place)> = Vec::new();
                        for (src, _) in std::mem::take(&mut srcs[q0]) {
                            steps.push((src, Place::Low));
                        }
                        for (src, _) in std::mem::take(&mut srcs[q1]) {
                            steps.push((src, Place::High));
                        }
                        steps.push((i, Place::Plain));
                        t.merge(&steps);
                    }
                    changed = true;
                }
            }
            _ => {
                for &q in inst.qubits() {
                    changed |=
                        settle_trailing_1q(q, &mut pending_1q, &last_2q, &mut output, &mut srcs, t);
                    last_2q[q] = None;
                }
                output.push(inst.clone());
                t.keep(i);
            }
        }
    }

    for q in 0..n {
        changed |= settle_trailing_1q(q, &mut pending_1q, &last_2q, &mut output, &mut srcs, t);
    }

    if changed {
        t.commit();
        Cow::Owned(circuit.with_instructions(output))
    } else {
        t.discard();
        circuit
    }
}

/// Emit the 1q run pending on `q`, folding it into the last `Fused2q` on `q` when that
/// gate is the most recent output touching `q`. A diagonal block keeps a non-diagonal
/// run out so the diagonal batch kernels still see it. Returns whether it folded.
pub(super) fn settle_trailing_1q(
    q: usize,
    pending: &mut [Option<[[Complex64; 2]; 2]>],
    last_2q: &[Option<usize>],
    output: &mut Vec<Instruction>,
    srcs: &mut [Vec<(usize, Place)>],
    t: &mut Tracer,
) -> bool {
    let (Some(u), Some(at)) = (pending[q], last_2q[q]) else {
        flush_indexed_1q(q, pending, output, srcs, t);
        return false;
    };
    let Instruction::Gate {
        gate: Gate::Fused2q(m),
        targets,
    } = &mut output[at]
    else {
        unreachable!("last_2q indexes a Fused2q");
    };
    let m_diagonal = is_diagonal_4x4(m);
    let u_diagonal = is_diagonal_2x2(&u);
    let place = if targets[0] == q {
        Place::Low
    } else {
        Place::High
    };
    let fold = !m_diagonal || u_diagonal;
    if fold {
        **m = mat_mul_4x4(&embed_1q_matrix(&u, q, targets[0]), m);
    }
    let placed: Vec<(usize, Place)> = if t.on {
        srcs[q].iter().map(|&(src, _)| (src, place)).collect()
    } else {
        Vec::new()
    };
    t.guard_output_diag_4x4(at, m_diagonal);
    if m_diagonal {
        t.guard_diag_4x4(&placed, u_diagonal);
    }
    if !fold {
        flush_indexed_1q(q, pending, output, srcs, t);
        return false;
    }
    t.extend(at, &placed);
    pending[q] = None;
    srcs[q].clear();
    true
}

#[inline]
pub(super) fn same_unordered_pair(a0: usize, a1: usize, b0: usize, b1: usize) -> bool {
    (a0 == b0 && a1 == b1) || (a0 == b1 && a1 == b0)
}

#[inline]
pub(super) fn orient_2q_matrix(
    mat: &[[Complex64; 4]; 4],
    targets: &[usize],
    q0: usize,
    q1: usize,
) -> [[Complex64; 4]; 4] {
    if targets[0] == q0 && targets[1] == q1 {
        *mat
    } else {
        swap_qubit_order_4x4(mat)
    }
}

#[inline]
pub(super) fn embed_1q_matrix(
    mat: &[[Complex64; 2]; 2],
    target: usize,
    q0: usize,
) -> [[Complex64; 4]; 4] {
    let id = Gate::Id.matrix_2x2();
    if target == q0 {
        kron_2x2(mat, &id)
    } else {
        kron_2x2(&id, mat)
    }
}

pub(super) struct PairRun {
    pub(super) q0: usize,
    pub(super) q1: usize,
    pub(super) acc: [[Complex64; 4]; 4],
    pub(super) fused_2q_count: usize,
    pub(super) has_nondiagonal_2q: bool,
    pub(super) originals: Vec<Instruction>,
    pub(super) srcs: Vec<(usize, Place)>,
    pub(super) src_idx: Vec<usize>,
}

impl PairRun {
    pub(super) fn new(
        q0: usize,
        q1: usize,
        mat: [[Complex64; 4]; 4],
        original: Instruction,
        index: usize,
        t: &mut Tracer,
    ) -> Self {
        t.guard_diag_4x4(&[(index, Place::Plain)], is_diagonal_4x4(&mat));
        Self {
            q0,
            q1,
            acc: mat,
            fused_2q_count: 1,
            has_nondiagonal_2q: !is_diagonal_4x4(&mat),
            originals: vec![original],
            srcs: t.seed(index, Place::Plain),
            src_idx: t.seed_idx(index),
        }
    }

    #[inline]
    pub(super) fn can_accept_pair(&self, q0: usize, q1: usize) -> bool {
        same_unordered_pair(self.q0, self.q1, q0, q1)
    }

    #[inline]
    pub(super) fn can_accept_1q(&self, q: usize) -> bool {
        q == self.q0 || q == self.q1
    }

    pub(super) fn push_2q(
        &mut self,
        mat: [[Complex64; 4]; 4],
        targets: &[usize],
        original: Instruction,
        index: usize,
        t: &mut Tracer,
    ) {
        let oriented = orient_2q_matrix(&mat, targets, self.q0, self.q1);
        let place = if targets[0] == self.q0 && targets[1] == self.q1 {
            Place::Plain
        } else {
            Place::Swapped
        };
        t.guard_diag_4x4(&[(index, place)], is_diagonal_4x4(&oriented));
        self.acc = mat_mul_4x4(&oriented, &self.acc);
        self.fused_2q_count += 1;
        self.has_nondiagonal_2q |= !is_diagonal_4x4(&oriented);
        self.originals.push(original);
        t.note(&mut self.srcs, index, place);
        t.note_idx(&mut self.src_idx, index);
    }

    pub(super) fn push_1q(
        &mut self,
        mat: [[Complex64; 2]; 2],
        target: usize,
        original: Instruction,
        index: usize,
        t: &mut Tracer,
    ) {
        let embedded = embed_1q_matrix(&mat, target, self.q0);
        let place = if target == self.q0 {
            Place::Low
        } else {
            Place::High
        };
        self.acc = mat_mul_4x4(&embedded, &self.acc);
        self.originals.push(original);
        t.note(&mut self.srcs, index, place);
        t.note_idx(&mut self.src_idx, index);
    }

    pub(super) fn should_fuse(&self) -> bool {
        self.fused_2q_count >= 2 && self.has_nondiagonal_2q
    }
}

pub(super) fn flush_pair_run(
    run: &mut Option<PairRun>,
    output: &mut Vec<Instruction>,
    changed: &mut bool,
    t: &mut Tracer,
) {
    let Some(run) = run.take() else {
        return;
    };
    if run.should_fuse() {
        output.push(Instruction::Gate {
            gate: Gate::Fused2q(Box::new(run.acc)),
            targets: smallvec![run.q0, run.q1],
        });
        t.merge(&run.srcs);
        *changed = true;
    } else {
        output.extend(run.originals);
        for src in run.src_idx {
            t.keep(src);
        }
    }
}

/// Per instruction, whether it is a 2q gate in a contiguous run on one pair that holds
/// at least two 2q gates, one of them not diagonal, with only 1q gates on the pair between
/// them: the runs `fuse_same_pair_2q_blocks` fuses. Reads gate kinds only, never a
/// matrix, so a binding cannot change the answer.
pub(super) fn same_pair_run_members(circuit: &Circuit) -> Vec<bool> {
    let mut members = vec![false; circuit.instructions.len()];
    let mut run: Option<(usize, usize, SmallVec<[usize; 4]>, bool)> = None;
    let mut flush = |run: &mut Option<(usize, usize, SmallVec<[usize; 4]>, bool)>| {
        if let Some((_, _, gates, moving)) = run.take()
            && gates.len() >= 2
            && moving
        {
            for i in gates {
                members[i] = true;
            }
        }
    };
    for (i, inst) in circuit.instructions.iter().enumerate() {
        match inst {
            Instruction::Gate {
                gate: gate @ (Gate::Cx | Gate::Cz | Gate::Fused2q(_) | Gate::PauliRot(_)),
                targets,
            } if gate.num_qubits() == 2 => {
                let moving = match gate {
                    Gate::Cz => false,
                    Gate::PauliRot(data) => data.axes().iter().any(|a| !matches!(a, PauliAxis::Z)),
                    _ => true,
                };
                match &mut run {
                    Some((q0, q1, gates, run_moving))
                        if same_unordered_pair(*q0, *q1, targets[0], targets[1]) =>
                    {
                        gates.push(i);
                        *run_moving |= moving;
                    }
                    _ => {
                        flush(&mut run);
                        run = Some((targets[0], targets[1], smallvec![i], moving));
                    }
                }
            }
            Instruction::Gate { gate, targets }
                if gate.try_matrix_2x2().is_some()
                    && run
                        .as_ref()
                        .is_some_and(|(q0, q1, ..)| targets[0] == *q0 || targets[0] == *q1) => {}
            _ => flush(&mut run),
        }
    }
    flush(&mut run);
    members
}

/// Fuse contiguous same-pair `Fused2q` runs into one larger `Fused2q`.
///
/// Consumes only `Fused2q` gates and 1q gates on the same pair, and fuses only runs
/// holding at least two 2q units. All-diagonal runs are left for the cheaper diagonal
/// batch kernels.
pub(super) fn fuse_same_pair_2q_blocks<'a>(
    input: Cow<'a, Circuit>,
    t: &mut Tracer,
) -> Cow<'a, Circuit> {
    let circuit = input.as_ref();
    let mut output: Vec<Instruction> = Vec::with_capacity(circuit.instructions.len());
    let mut run: Option<PairRun> = None;
    let mut changed = false;
    t.begin();

    for (i, inst) in circuit.instructions.iter().enumerate() {
        if let Instruction::Gate {
            gate: Gate::Fused2q(mat),
            targets,
        } = inst
        {
            if let Some(active) = &mut run {
                if active.can_accept_pair(targets[0], targets[1]) {
                    active.push_2q(**mat, targets, inst.clone(), i, t);
                } else {
                    flush_pair_run(&mut run, &mut output, &mut changed, t);
                    run = Some(PairRun::new(
                        targets[0],
                        targets[1],
                        **mat,
                        inst.clone(),
                        i,
                        t,
                    ));
                }
            } else {
                run = Some(PairRun::new(
                    targets[0],
                    targets[1],
                    **mat,
                    inst.clone(),
                    i,
                    t,
                ));
            }
        } else if let Instruction::Gate { gate, targets } = inst
            && let Some(mat) = gate.try_matrix_2x2()
        {
            if let Some(active) = &mut run {
                if active.can_accept_1q(targets[0]) {
                    active.push_1q(mat, targets[0], inst.clone(), i, t);
                } else {
                    flush_pair_run(&mut run, &mut output, &mut changed, t);
                    output.push(inst.clone());
                    t.keep(i);
                }
            } else {
                output.push(inst.clone());
                t.keep(i);
            }
        } else {
            flush_pair_run(&mut run, &mut output, &mut changed, t);
            output.push(inst.clone());
            t.keep(i);
        }
    }

    flush_pair_run(&mut run, &mut output, &mut changed, t);

    if changed {
        t.commit();
        Cow::Owned(circuit.with_instructions(output))
    } else {
        t.discard();
        input
    }
}

/// A 2q gate a `Multi2q` tile can carry as its dense 4x4. Diagonal gates stay out, since
/// the diagonal batch passes serve them without a dense multiply.
pub(super) fn is_tileable_2q(inst: &Instruction) -> bool {
    matches!(
        inst,
        Instruction::Gate {
            gate: Gate::Fused2q(_) | Gate::Cx | Gate::Swap,
            targets,
        } if targets.len() == 2
    )
}

/// Reorder each run of consecutive tileable 2q gates so that gates sharing one subcube
/// tile sit next to each other, ready for `fuse_multi_2q_gates` to batch.
///
/// Each tile is filled by one scan of the run in order: a gate joins while it fits
/// the tile and no gate skipped earlier in the scan shares a qubit with it, so every
/// move commutes a gate past disjoint ones only. Quantum volume at 24 qubits takes 31
/// passes over the state, against 54 when each layer is packed on its own. Returns the
/// input when nothing moves.
pub(crate) fn reorder_fused2q_into_tiles<'a>(
    input: Cow<'a, Circuit>,
    t: &mut Tracer,
) -> Cow<'a, Circuit> {
    let circuit = input.as_ref();
    let mut output: Vec<Instruction> = Vec::with_capacity(circuit.instructions.len());
    let source = &circuit.instructions;
    let mut window: Vec<usize> = Vec::new();
    let mut blocked = vec![false; circuit.num_qubits];
    let mut changed = false;
    t.begin();

    for (i, inst) in source.iter().enumerate() {
        if is_tileable_2q(inst) {
            window.push(i);
        } else {
            flush_tile_window(
                source,
                &mut window,
                &mut blocked,
                &mut output,
                &mut changed,
                t,
            );
            output.push(inst.clone());
            t.keep(i);
        }
    }
    flush_tile_window(
        source,
        &mut window,
        &mut blocked,
        &mut output,
        &mut changed,
        t,
    );

    if changed {
        t.commit();
        Cow::Owned(circuit.with_instructions(output))
    } else {
        t.discard();
        input
    }
}

/// Emit a run of tileable 2q gates, given as indices into `source`, one tile at a
/// time. A scan stops looking once it has skipped twice as many gates as there are
/// qubits, which keeps long runs linear and lost no pass on quantum volume, HEA or
/// random circuits.
pub(super) fn flush_tile_window(
    source: &[Instruction],
    window: &mut Vec<usize>,
    blocked: &mut [bool],
    output: &mut Vec<Instruction>,
    changed: &mut bool,
    t: &mut Tracer,
) {
    let pair = |k: usize| {
        let Instruction::Gate { targets, .. } = &source[window[k]] else {
            unreachable!("the window holds tileable 2q gates only");
        };
        (targets[0], targets[1])
    };
    let skip_limit = 2 * blocked.len();
    let mut rest: Vec<usize> = (0..window.len()).collect();
    let mut order: Vec<usize> = Vec::with_capacity(window.len());
    let mut left: Vec<usize> = Vec::new();
    while !rest.is_empty() {
        let mut high: SmallVec<[usize; MULTI_2Q_HIGH_BUDGET]> = SmallVec::new();
        for (pos, &k) in rest.iter().enumerate() {
            if left.len() >= skip_limit {
                left.extend_from_slice(&rest[pos..]);
                break;
            }
            let (q0, q1) = pair(k);
            let joined = if blocked[q0] || blocked[q1] {
                None
            } else {
                multi_2q_join(&high, q0, q1, blocked.len())
            };
            match joined {
                Some(joined) => {
                    high = joined;
                    order.push(k);
                }
                None => {
                    blocked[q0] = true;
                    blocked[q1] = true;
                    left.push(k);
                }
            }
        }
        for &k in &left {
            let (q0, q1) = pair(k);
            blocked[q0] = false;
            blocked[q1] = false;
        }
        std::mem::swap(&mut rest, &mut left);
        left.clear();
    }
    if order.iter().enumerate().any(|(pos, &k)| pos != k) {
        *changed = true;
    }
    for k in order {
        let src = window[k];
        output.push(source[src].clone());
        t.keep(src);
    }
    window.clear();
}
