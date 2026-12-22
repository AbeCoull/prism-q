//! List scheduling of the backward walk: everything a pending split does not block runs
//! before the next split, so phases are applied to few rays and pins prune early.

use std::ops::Range;

use smallvec::SmallVec;

use super::lower::{Ket, Op};
use crate::error::Result;

/// Blocked operations held back before a split is forced. It bounds the work spent on a
/// circuit that ends in a refusal.
const WINDOW: usize = 128;

const NONE: u32 = u32::MAX;

#[derive(Debug)]
pub(super) enum Task {
    /// Gates that only multiply phases on wires nothing held back changes, named by
    /// instruction index and neither validated nor lowered yet.
    Phases(Range<usize>),
    Op(Op),
    Ket(Ket),
}

impl Task {
    fn splits(&self) -> bool {
        matches!(self, Task::Op(Op::Split(_) | Op::Dense(_)))
    }

    /// Visit each wire once, with whether the task commutes with a phase on it.
    fn for_each_wire(&self, mut visit: impl FnMut(usize, bool)) {
        match self {
            Task::Phases(_) => {}
            Task::Op(Op::Flip { target, controls }) => {
                controls.iter().for_each(|&q| visit(q, true));
                visit(*target, false);
            }
            Task::Op(Op::Swap(a, b)) => {
                visit(*a, false);
                visit(*b, false);
            }
            Task::Op(Op::Phase { wires, .. }) => wires.iter().for_each(|&q| visit(q, true)),
            Task::Op(Op::Split(split)) => {
                split.controls.iter().for_each(|&q| visit(q, true));
                let read = split.selector.iter().filter(|q| !split.flips.contains(q));
                read.for_each(|&q| visit(q, true));
                split.flips.iter().for_each(|&q| visit(q, false));
            }
            Task::Op(Op::Dense(dense)) => dense.targets.iter().for_each(|&q| visit(q, false)),
            Task::Ket(Ket::Pin(q, _)) => visit(*q, true),
            // The wire is dropped here, so it waits for every read.
            Task::Ket(Ket::Weight(q, _)) => visit(*q, false),
        }
    }
}

struct Node {
    /// `None` once run.
    task: Option<Task>,
    waiting: u32,
    dependents: SmallVec<[u32; 4]>,
}

/// Held-back tasks on one wire: the last that does not commute with a phase, and those
/// after it that do.
#[derive(Clone)]
struct Wire {
    barrier: u32,
    readers: SmallVec<[u32; 4]>,
}

pub(super) struct Scheduler {
    nodes: Vec<Node>,
    wires: Vec<Wire>,
    /// Splits that wait for nothing.
    ready: Vec<u32>,
    held: usize,
}

impl Scheduler {
    /// Whether phases on `wires` can run now. The wires are not checked against the
    /// register.
    pub(super) fn is_open(&self, wires: &[usize]) -> bool {
        self.held == 0
            || wires.iter().all(|&q| {
                self.wires.get(q).is_some_and(|wire| {
                    wire.barrier == NONE || self.nodes[wire.barrier as usize].task.is_none()
                })
            })
    }

    /// Hold `task` back, or return it when it can run now.
    fn admit(&mut self, task: Task) -> Option<Task> {
        let id = self.nodes.len() as u32;
        let mut waiting = 0;
        let (nodes, wires) = (&mut self.nodes, &mut self.wires);
        task.for_each_wire(|q, diagonal| {
            let wire = &wires[q];
            let readers = if diagonal { &[] } else { &wire.readers[..] };
            for &earlier in readers.iter().chain([&wire.barrier]) {
                if earlier != NONE && nodes[earlier as usize].task.is_some() {
                    nodes[earlier as usize].dependents.push(id);
                    waiting += 1;
                }
            }
        });
        let splits = task.splits();
        if waiting == 0 && !splits {
            return Some(task);
        }
        task.for_each_wire(|q, diagonal| {
            if diagonal {
                wires[q].readers.push(id);
            } else {
                wires[q].readers.clear();
                wires[q].barrier = id;
            }
        });
        if waiting == 0 {
            self.ready.push(id);
        }
        self.held += 1;
        self.nodes.push(Node {
            task: Some(task),
            waiting,
            dependents: SmallVec::new(),
        });
        None
    }

    /// Take the ready split that blocks the earliest held-back task.
    fn next_split(&mut self) -> Option<u32> {
        let first_blocked = |&id: &u32| {
            let dependents = &self.nodes[id as usize].dependents;
            dependents.first().copied().unwrap_or(NONE)
        };
        let ready = self.ready.iter().enumerate();
        let (at, _) = ready.min_by_key(|(_, id)| first_blocked(id))?;
        Some(self.ready.swap_remove(at))
    }

    /// Run `split` and everything it alone held back.
    fn release(&mut self, split: u32, run: &mut impl FnMut(Task) -> Result<()>) -> Result<()> {
        let mut runnable = vec![split];
        while let Some(id) = runnable.pop() {
            let node = &mut self.nodes[id as usize];
            let dependents = std::mem::take(&mut node.dependents);
            if let Some(task) = node.task.take() {
                run(task)?;
            }
            self.held -= 1;
            for next in dependents {
                let node = &mut self.nodes[next as usize];
                node.waiting -= 1;
                if node.waiting == 0 {
                    if node.task.as_ref().is_some_and(Task::splits) {
                        self.ready.push(next);
                    } else {
                        runnable.push(next);
                    }
                }
            }
        }
        Ok(())
    }
}

/// Feed every task `next` yields to `run`, in an order equivalent to the given one.
pub(super) fn schedule(
    num_qubits: usize,
    mut next: impl FnMut(&Scheduler) -> Result<Option<Task>>,
    mut run: impl FnMut(Task) -> Result<()>,
) -> Result<()> {
    let idle = Wire {
        barrier: NONE,
        readers: SmallVec::new(),
    };
    let mut scheduler = Scheduler {
        nodes: Vec::with_capacity(2 * WINDOW),
        wires: vec![idle; num_qubits],
        ready: Vec::new(),
        held: 0,
    };
    loop {
        while scheduler.held < WINDOW
            && let Some(task) = next(&scheduler)?
        {
            if let Some(task) = scheduler.admit(task) {
                run(task)?;
            }
        }
        match scheduler.next_split() {
            Some(split) => scheduler.release(split, &mut run)?,
            None => return Ok(()),
        }
    }
}
