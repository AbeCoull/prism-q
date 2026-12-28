//! Message layouts and the kernels that evaluate a tree.
//!
//! In a basis chosen for the join, every contraction is a batched matrix product after a
//! Walsh transform. The index bits of the two inputs, lowest first, are
//!
//! - `[convolved | shared | batch | left]` and `[convolved | shared | batch | right]`,
//!
//! where `batch` spans the forms all three interfaces have in common, `shared` the rest of
//! what the inputs have in common, `left` and `right` what each input alone passes on, and
//! a pair of `convolved` bits is passed on only as its XOR. The output is indexed by
//! `[XORs | left | right | batch]` and stored through a linear map into the layout the
//! next join wants.

use std::ops::Range;

use super::spaces::{Algebra, Space, combine};
use super::system::Factor;
use super::tree::Ranked;
use crate::backend::simd::walsh_hadamard;

/// Lanes of the dot product, fixed so that the summation order is.
const LANES: usize = 4;

/// Region of the arena, in complex entries: all real parts, then all imaginary parts.
#[derive(Clone, Copy, Debug)]
struct Region {
    offset: usize,
    bits: u32,
}

impl Region {
    fn range(&self) -> Range<usize> {
        2 * self.offset..2 * (self.offset + (1 << self.bits))
    }
}

/// Nonzero entry of a factor's table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Entry {
    One,
    Cos,
    Sin,
}

#[derive(Debug)]
struct Leaf {
    out: Region,
    /// Cosine and sine this factor reads.
    trig: usize,
    /// Output index and value of each assignment that contributes.
    entries: Vec<(u8, Entry)>,
}

#[derive(Debug)]
struct Join {
    left: Region,
    right: Region,
    out: Region,
    convolved: u32,
    shared: u32,
    batch: u32,
    left_only: u32,
    right_only: u32,
    /// Stored index bits each output index bit flips.
    columns: Vec<u32>,
}

#[derive(Debug)]
enum Step {
    Leaf(Leaf),
    Join(Join),
}

/// Evaluation order of a tree with a place in one arena for every message.
pub(super) struct Schedule {
    order: Vec<usize>,
    regions: Vec<Region>,
    /// Complex entries live at the peak.
    pub(super) entries: usize,
    /// Largest number of convolved bits, which sizes the join scratch.
    convolved: usize,
}

impl Schedule {
    /// Every interface must have fewer than 32 dimensions.
    pub(super) fn new(ranked: &Ranked, convolved: usize) -> Self {
        let tree = &ranked.tree;
        let nodes = ranked.exposed.len();
        let bits = |n: usize| ranked.exposed[n].dim() as u32;
        let size = |n: usize| 1usize << bits(n);
        let mut peak = vec![0usize; nodes];
        let mut first = vec![0usize; tree.joins.len()];
        let top_down = tree.top_down();
        for &node in top_down.iter().rev() {
            peak[node] = size(node);
            if let Some([a, b]) = tree.kids(node) {
                let held = size(a) + size(b) + size(node);
                let led_by = |x: usize, y: usize| peak[x].max(size(x) + peak[y]).max(held);
                let (ab, ba) = (led_by(a, b), led_by(b, a));
                first[node - tree.leaves] = usize::from(ba < ab);
                peak[node] = ab.min(ba);
            }
        }

        let mut order = Vec::with_capacity(nodes);
        let mut stack = vec![(tree.root, false)];
        while let Some((node, visited)) = stack.pop() {
            match tree.kids(node) {
                Some(kids) if !visited => {
                    let lead = first[node - tree.leaves];
                    stack.push((node, true));
                    stack.push((kids[1 - lead], false));
                    stack.push((kids[lead], false));
                }
                _ => order.push(node),
            }
        }

        let mut regions = vec![Region { offset: 0, bits: 0 }; nodes];
        let mut live: Vec<(usize, usize, usize)> = Vec::new();
        let mut entries = 0;
        for &node in &order {
            let mut offset = 0;
            let mut at = live.len();
            for (i, &(start, end, _)) in live.iter().enumerate() {
                if offset + size(node) <= start {
                    at = i;
                    break;
                }
                offset = end;
            }
            live.insert(at, (offset, offset + size(node), node));
            entries = entries.max(offset + size(node));
            regions[node] = Region {
                offset,
                bits: bits(node),
            };
            if let Some(kids) = tree.kids(node) {
                live.retain(|(_, _, n)| !kids.contains(n));
            }
        }
        Self {
            order,
            regions,
            entries,
            convolved,
        }
    }

    /// Memory of the messages and the join scratch.
    pub(super) fn bytes(&self) -> usize {
        let message = 2 * size_of::<f64>();
        let scratch = message + size_of::<u32>();
        self.entries * message + (scratch << self.convolved)
    }
}

/// Steps that evaluate a tree, in order. The last one writes the result.
#[derive(Debug)]
pub(super) struct Program {
    steps: Vec<Step>,
    root: Region,
}

impl Program {
    /// `trig` gives the slot each factor reads its angle from.
    pub(super) fn new(
        ranked: &Ranked,
        schedule: &Schedule,
        factors: &[Factor],
        trig: impl Fn(&Factor) -> usize,
        algebra: &mut Algebra,
    ) -> Self {
        let tree = &ranked.tree;
        let mut layouts = ranked.exposed.clone();
        let mut steps: Vec<Option<Step>> = ranked.exposed.iter().map(|_| None).collect();
        for node in tree.top_down() {
            let out = schedule.regions[node];
            steps[node] = Some(match tree.kids(node) {
                None => Step::Leaf(leaf(
                    &factors[node],
                    trig(&factors[node]),
                    &layouts[node],
                    out,
                    algebra,
                )),
                Some([a, b]) => {
                    let (join, left, right) = join(
                        [a, b].map(|n| (&ranked.exposed[n], schedule.regions[n])),
                        (&layouts[node], out),
                        algebra,
                    );
                    layouts[a] = left;
                    layouts[b] = right;
                    Step::Join(join)
                }
            });
        }
        Self {
            steps: schedule
                .order
                .iter()
                .filter_map(|&n| steps[n].take())
                .collect(),
            root: schedule.regions[tree.root],
        }
    }

    /// `arena` holds two values for each entry of the schedule.
    pub(super) fn run(
        &self,
        trig: &[(f64, f64)],
        arena: &mut [f64],
        scratch: &mut Scratch,
    ) -> (f64, f64) {
        for step in &self.steps {
            match step {
                Step::Leaf(leaf) => leaf.run(trig, arena),
                Step::Join(join) => join.run(arena, scratch),
            }
        }
        let root = &arena[self.root.range()];
        (root[0], root[1])
    }
}

/// Buffers of one join, sized by its convolved bits.
#[derive(Default, Debug)]
pub(super) struct Scratch {
    sums: Vec<f64>,
    stored: Vec<u32>,
}

impl Scratch {
    pub(super) fn reserve(&mut self, convolved: usize) {
        let size = 1usize << convolved;
        if self.stored.len() < size {
            self.sums.resize(2 * size, 0.0);
            self.stored.resize(size, 0);
        }
    }
}

fn leaf(factor: &Factor, trig: usize, layout: &Space, out: Region, algebra: &mut Algebra) -> Leaf {
    let mut basis = Space::empty(algebra.words());
    for form in [&factor.activation.form, &factor.branch.form] {
        let mut row = Space::empty(algebra.words());
        row.push(form);
        let new = algebra.complement(&[&basis], &row);
        basis.extend(&new);
    }
    let mut coordinates = algebra.coordinates(&basis);
    let activation = coordinates.of(&factor.activation.form);
    let branch = coordinates.of(&factor.branch.form);
    let index: Vec<u64> = layout.rows().map(|form| coordinates.of(form)).collect();
    let odd = |form: u64, y: u64| (form & y).count_ones() & 1 == 1;
    let entries = (0..1u64 << basis.dim())
        .filter_map(|y| {
            let active = odd(activation, y) ^ factor.activation.constant;
            let branched = odd(branch, y) ^ factor.branch.constant;
            let entry = match (active, branched) {
                (false, false) => Entry::One,
                (false, true) => return None,
                (true, false) => Entry::Cos,
                (true, true) => Entry::Sin,
            };
            let at = index
                .iter()
                .enumerate()
                .fold(0, |at, (i, &form)| at | u8::from(odd(form, y)) << i);
            Some((at, entry))
        })
        .collect();
    Leaf { out, trig, entries }
}

/// Join of two messages into `target`, with the layouts it reads them in.
fn join(
    [(a, left), (b, right)]: [(&Space, Region); 2],
    (target, out): (&Space, Region),
    algebra: &mut Algebra,
) -> (Join, Space, Space) {
    let common = algebra.meet(&[a], &[b]);
    let batch = algebra.meet(&[&common], &[target]);
    let shared = algebra.complement(&[&batch], &common);
    let from_a = algebra.meet(&[a], &[target]);
    let from_b = algebra.meet(&[b], &[target]);
    let left_only = algebra.complement(&[&batch], &from_a);
    let right_only = algebra.complement(&[&batch], &from_b);
    let xors = algebra.complement(&[&from_a, &from_b], target);

    let mut both = a.clone();
    both.extend(&algebra.complement(&[a], b));
    let mut split = algebra.coordinates(&both);
    let own = (1u64 << a.dim()) - 1;
    let mut layout_a = Space::empty(algebra.words());
    let mut layout_b = Space::empty(algebra.words());
    for form in xors.rows() {
        let combination = split.of(form);
        layout_a.push(&combine(&both, combination & own));
        layout_b.push(&combine(&both, combination & !own));
    }
    let mut produced = xors.clone();
    for part in [&shared, &batch] {
        layout_a.extend(part);
        layout_b.extend(part);
    }
    layout_a.extend(&left_only);
    layout_b.extend(&right_only);
    for part in [&left_only, &right_only, &batch] {
        produced.extend(part);
    }

    let mut coordinates = algebra.coordinates(&produced);
    let mut columns = vec![0u32; produced.dim()];
    for (i, form) in target.rows().enumerate() {
        let combination = coordinates.of(form);
        for (j, column) in columns.iter_mut().enumerate() {
            *column |= ((combination >> j & 1) as u32) << i;
        }
    }
    let join = Join {
        left,
        right,
        out,
        convolved: xors.dim() as u32,
        shared: shared.dim() as u32,
        batch: batch.dim() as u32,
        left_only: left_only.dim() as u32,
        right_only: right_only.dim() as u32,
        columns,
    };
    (join, layout_a, layout_b)
}

impl Leaf {
    fn run(&self, trig: &[(f64, f64)], arena: &mut [f64]) {
        let (cos, sin) = trig[self.trig];
        let out = &mut arena[self.out.range()];
        out.fill(0.0);
        let (re, im) = out.split_at_mut(1 << self.out.bits);
        for &(at, entry) in &self.entries {
            match entry {
                Entry::One => re[at as usize] += 1.0,
                Entry::Cos => re[at as usize] += cos,
                Entry::Sin => im[at as usize] += sin,
            }
        }
    }
}

impl Join {
    fn run(&self, arena: &mut [f64], scratch: &mut Scratch) {
        let Ok([a, b, out]) =
            arena.get_disjoint_mut([self.left.range(), self.right.range(), self.out.range()])
        else {
            unreachable!("live messages overlap");
        };
        let block = 1usize << self.convolved;
        if self.convolved > 0 {
            a.chunks_exact_mut(block).for_each(walsh_hadamard);
            b.chunks_exact_mut(block).for_each(walsh_hadamard);
        }
        let scale = 1.0 / block as f64;
        let (low, high) = self.columns.split_at(self.convolved as usize);
        let stored = &mut scratch.stored[..block];
        stored[0] = 0;
        for (i, &column) in low.iter().enumerate() {
            let (known, new) = stored.split_at_mut(1 << i);
            new.iter_mut()
                .zip(known)
                .for_each(|(n, k)| *n = *k ^ column);
        }

        let (a_re, a_im) = a.split_at(a.len() / 2);
        let (b_re, b_im) = b.split_at(b.len() / 2);
        let (out_re, out_im) = out.split_at_mut(1 << self.out.bits);
        let (sum_re, sum_im) = scratch.sums[..2 * block].split_at_mut(block);
        let run = 1usize << (self.convolved + self.shared);
        let batch_shift = self.left_only + self.right_only;
        let mut base = 0u32;
        for k in 0..1usize << high.len() {
            if k > 0 {
                // Counting up flips the lowest set bit of `k` and every bit below it.
                let flipped = k.trailing_zeros() as usize;
                base = high[..=flipped].iter().fold(base, |base, c| base ^ c);
            }
            let batch = k >> batch_shift;
            let left = k & ((1 << self.left_only) - 1);
            let right = k >> self.left_only & ((1 << self.right_only) - 1);
            let from_a = (left << self.batch | batch) * run;
            let from_b = (right << self.batch | batch) * run;
            let a = (&a_re[from_a..from_a + run], &a_im[from_a..from_a + run]);
            let b = (&b_re[from_b..from_b + run], &b_im[from_b..from_b + run]);
            if self.convolved == 0 {
                let (re, im) = dot(a, b);
                out_re[base as usize] = re;
                out_im[base as usize] = im;
                continue;
            }
            sum_re.fill(0.0);
            sum_im.fill(0.0);
            for n in (0..run).step_by(block) {
                let (ar, ai) = (&a.0[n..n + block], &a.1[n..n + block]);
                let (br, bi) = (&b.0[n..n + block], &b.1[n..n + block]);
                for x in 0..block {
                    sum_re[x] += ar[x] * br[x] - ai[x] * bi[x];
                    sum_im[x] += ar[x] * bi[x] + ai[x] * br[x];
                }
            }
            walsh_hadamard(sum_re);
            walsh_hadamard(sum_im);
            for (x, &at) in stored.iter().enumerate() {
                out_re[(base ^ at) as usize] = sum_re[x] * scale;
                out_im[(base ^ at) as usize] = sum_im[x] * scale;
            }
        }
    }
}

/// `Σ a b` over split complex slices of one length.
fn dot(a: (&[f64], &[f64]), b: (&[f64], &[f64])) -> (f64, f64) {
    if a.0.len() == 1 {
        return (
            a.0[0] * b.0[0] - a.1[0] * b.1[0],
            a.0[0] * b.1[0] + a.1[0] * b.0[0],
        );
    }
    let (mut re, mut im) = ([0.0; LANES], [0.0; LANES]);
    let chunks = a.0.chunks(LANES).zip(a.1.chunks(LANES));
    let others = b.0.chunks(LANES).zip(b.1.chunks(LANES));
    for ((ar, ai), (br, bi)) in chunks.zip(others) {
        for (x, (((ar, ai), br), bi)) in ar.iter().zip(ai).zip(br).zip(bi).enumerate() {
            re[x] += ar * br - ai * bi;
            im[x] += ar * bi + ai * br;
        }
    }
    (re.iter().sum(), im.iter().sum())
}
