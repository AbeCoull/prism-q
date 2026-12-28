//! Order search: elimination orders give the first trees, and exchanges of neighboring
//! subtrees, priced by the ranks they change, improve the best of them.

use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::ParityLimits;
use super::spaces::{Algebra, Space};
use super::system::Scopes;
use crate::engines::unified_pauli::quotient::gf2::{Echelon, overlap, set_bits};

const SEARCH_SEED: u64 = 42;
/// Trees kept for descent once every start is priced.
const DESCENTS: usize = 4;
/// Added to every join, so that many small ones do not look free.
const JOIN_OVERHEAD: u128 = 32;
/// Exponents saturate here, far above any limit and far below overflow of a sum.
const MAX_EXPONENT: usize = 100;

/// Dimensions that price one join.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Shape {
    pub(super) left: usize,
    pub(super) right: usize,
    pub(super) out: usize,
    /// Rank of the sum of the two interfaces.
    pub(super) join: usize,
    /// `log2` of the complex products once the convolved bits are Walsh transformed: the
    /// rank of the output interface plus the intersection of the inputs.
    pub(super) product: usize,
}

impl Shape {
    pub(super) fn of(left: &Space, right: &Space, out: &Space, algebra: &mut Algebra) -> Self {
        let shared = algebra.meet(&[left], &[right]);
        Self {
            left: left.dim(),
            right: right.dim(),
            out: out.dim(),
            join: left.dim() + right.dim() - shared.dim(),
            product: algebra.rank(&[out, &shared]),
        }
    }

    /// Products, plus a quarter of one for each butterfly of the transforms.
    pub(super) fn work(&self) -> u128 {
        let size = |bits: usize| 1u128 << bits.min(MAX_EXPONENT);
        let convolved = (self.join - self.product) as u128;
        let moved = size(self.left) + size(self.right) + size(self.out);
        size(self.product) + convolved * moved / 4 + JOIN_OVERHEAD
    }
}

/// Binary tree over the factors: ids below `leaves` are factors, the rest are joins.
pub(super) struct Tree {
    pub(super) leaves: usize,
    pub(super) joins: Vec<[usize; 2]>,
    pub(super) root: usize,
}

impl Tree {
    fn join(&mut self, a: usize, b: usize) -> usize {
        self.joins.push([a, b]);
        self.leaves + self.joins.len() - 1
    }

    pub(super) fn kids(&self, node: usize) -> Option<[usize; 2]> {
        node.checked_sub(self.leaves).map(|j| self.joins[j])
    }

    /// Nodes with every parent ahead of its children.
    pub(super) fn top_down(&self) -> Vec<usize> {
        let mut order = vec![self.root];
        let mut next = 0;
        while let Some(&node) = order.get(next) {
            order.extend(self.kids(node).into_iter().flatten());
            next += 1;
        }
        order
    }

    /// Tree that joins, for each variable in turn, every node still reading it.
    fn from_order(scopes: &Scopes, order: &[u32]) -> Self {
        let words = scopes.vars.div_ceil(64).max(1);
        let mut tree = Self {
            leaves: scopes.factors.len(),
            joins: Vec::new(),
            root: 0,
        };
        let mut live: Vec<(usize, Vec<u64>)> = scopes
            .factors
            .iter()
            .enumerate()
            .map(|(i, scope)| (i, bits(words, scope)))
            .collect();
        for &v in order {
            let (word, bit) = (v as usize / 64, 1u64 << (v % 64));
            let (bucket, rest) = live.into_iter().partition(|(_, s)| s[word] & bit != 0);
            live = rest;
            if let Some((node, mut scope)) = tree.join_all(bucket) {
                scope[word] &= !bit;
                live.push((node, scope));
            }
        }
        if let Some((root, _)) = tree.join_all(live) {
            tree.root = root;
        }
        tree
    }

    fn join_all(&mut self, mut bucket: Vec<(usize, Vec<u64>)>) -> Option<(usize, Vec<u64>)> {
        while bucket.len() > 1 {
            bucket.sort_by_key(|(node, s)| std::cmp::Reverse((count(s), *node)));
            let (a, mut scope) = bucket.pop()?;
            let (b, other) = bucket.pop()?;
            scope.iter_mut().zip(&other).for_each(|(x, y)| *x |= y);
            bucket.push((self.join(a, b), scope));
        }
        bucket.pop()
    }
}

fn bits(words: usize, scope: &[u32]) -> Vec<u64> {
    let mut row = vec![0u64; words];
    for &v in scope {
        row[v as usize / 64] |= 1 << (v % 64);
    }
    row
}

fn count(row: &[u64]) -> u32 {
    row.iter().map(|w| w.count_ones()).sum()
}

#[derive(Clone, Copy)]
enum Rule {
    Degree,
    Fill,
}

/// Greedy elimination order and its width, the most neighbors a variable had when it was
/// eliminated. Equal scores go by `tie`, then by index.
fn eliminate(scopes: &Scopes, rule: Rule, tie: &[u32], work: &mut u64) -> (Vec<u32>, usize) {
    let (n, words) = (scopes.vars, scopes.vars.div_ceil(64).max(1));
    let mut adjacent = vec![0u64; n * words];
    for scope in scopes.factors.iter().chain(&scopes.extra) {
        let row = bits(words, scope);
        for &v in scope {
            let start = v as usize * words;
            let own = &mut adjacent[start..start + words];
            own.iter_mut().zip(&row).for_each(|(x, y)| *x |= y);
            own[v as usize / 64] &= !(1 << (v % 64));
        }
        *work += (scope.len() * words) as u64;
    }
    let row = |adjacent: &[u64], v: usize| adjacent[v * words..(v + 1) * words].to_vec();
    let score = |adjacent: &[u64], v: usize, work: &mut u64| {
        let own = &adjacent[v * words..(v + 1) * words];
        let degree = count(own);
        match rule {
            Rule::Degree => {
                *work += words as u64;
                degree
            }
            Rule::Fill => {
                *work += degree as u64 * words as u64;
                let linked: u32 = set_bits(own)
                    .map(|j| overlap(own, &adjacent[j * words..(j + 1) * words]))
                    .sum();
                (degree * degree.saturating_sub(1) - linked) / 2
            }
        }
    };
    let mut scores: Vec<u32> = (0..n).map(|v| score(&adjacent, v, work)).collect();
    let mut live: Vec<usize> = (0..n).collect();
    let mut order = Vec::with_capacity(n);
    let mut width = 0;
    while let Some((at, &v)) = live
        .iter()
        .enumerate()
        .min_by_key(|&(_, &v)| (scores[v], tie[v], v))
    {
        *work += live.len() as u64;
        live.swap_remove(at);
        order.push(v as u32);
        let around = row(&adjacent, v);
        width = width.max(count(&around) as usize);
        let mut stale = around.clone();
        for j in set_bits(&around) {
            let own = &mut adjacent[j * words..(j + 1) * words];
            own.iter_mut().zip(&around).for_each(|(x, y)| *x |= y);
            own[j / 64] &= !(1 << (j % 64));
            own[v / 64] &= !(1 << (v % 64));
            if matches!(rule, Rule::Fill) {
                stale.iter_mut().zip(own.iter()).for_each(|(x, y)| *x |= y);
            }
        }
        for j in set_bits(&stale) {
            scores[j] = score(&adjacent, j, work);
        }
    }
    (order, width)
}

/// Tree with the interface each node shares with the rest of the factors.
pub(super) struct Ranked {
    pub(super) tree: Tree,
    pub(super) exposed: Vec<Space>,
    costs: Vec<u128>,
    pub(super) work: u128,
}

impl Ranked {
    pub(super) fn new(tree: Tree, spans: &[Space], algebra: &mut Algebra) -> Self {
        let exposed = interfaces(&tree, spans, algebra);
        let costs: Vec<u128> = (0..tree.joins.len())
            .map(|j| {
                let [a, b] = tree.joins[j];
                Shape::of(&exposed[a], &exposed[b], &exposed[tree.leaves + j], algebra).work()
            })
            .collect();
        let work = costs.iter().sum();
        Self {
            tree,
            exposed,
            costs,
            work,
        }
    }

    /// Exchange child `out` of join `inner`, itself child `side` of join `outer`, with its
    /// sibling, when that removes some of the work.
    ///
    /// Only the interface of `inner` changes, and the four around it determine the new one.
    fn exchange(
        &mut self,
        (outer, side): (usize, usize),
        out: usize,
        algebra: &mut Algebra,
    ) -> bool {
        let inner = self.tree.joins[outer][side];
        let Some(kids) = self.tree.kids(inner) else {
            return false;
        };
        let inner = inner - self.tree.leaves;
        let (kept, moved, sibling) = (kids[1 - out], kids[out], self.tree.joins[outer][1 - side]);
        let [x, y, z, top] = [kept, sibling, moved, outer + self.tree.leaves].map(|n| {
            let space: &Space = &self.exposed[n];
            space
        });
        let interface = algebra.meet(&[x, y], &[z, top]);
        let lower = Shape::of(x, y, &interface, algebra).work();
        let upper = Shape::of(&interface, z, top, algebra).work();
        let old = self.costs[inner] + self.costs[outer];
        if lower + upper >= old {
            return false;
        }
        self.work = self.work - old + lower + upper;
        self.costs[inner] = lower;
        self.costs[outer] = upper;
        self.exposed[inner + self.tree.leaves] = interface;
        self.tree.joins[inner] = [kept, sibling];
        self.tree.joins[outer][1 - side] = moved;
        true
    }

    /// Take improving exchanges until none is left or the budget is spent.
    fn descend(&mut self, algebra: &mut Algebra, budget: u64) {
        let mut moved = true;
        while moved {
            moved = false;
            for outer in 0..self.tree.joins.len() {
                for (side, out) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    if algebra.work >= budget {
                        return;
                    }
                    moved |= self.exchange((outer, side), out, algebra);
                }
            }
        }
    }
}

/// Interface of every node: the intersection of the span of its factors with the span of
/// all the others.
///
/// With `S` and `L` the spans of two siblings and `E` the interface of their parent, the
/// pairs `(s, e)` in `S x E` whose sum lies in `L` give both answers: the sums span the
/// interface of `L`, and the `s` that of `S`. One elimination modulo the larger span
/// serves the two.
fn interfaces(tree: &Tree, spans: &[Space], algebra: &mut Algebra) -> Vec<Space> {
    let words = algebra.words();
    let order = tree.top_down();
    let mut bases: Vec<Option<Echelon>> = spans
        .iter()
        .map(|span| {
            let mut basis = algebra.echelon(1);
            for row in span.rows() {
                basis.insert(row);
            }
            Some(basis)
        })
        .collect();
    bases.resize(tree.leaves + tree.joins.len(), None);
    let larger = |bases: &[Option<Echelon>], [a, b]: [usize; 2]| {
        let rank = |n: usize| bases[n].as_ref().map_or(0, Echelon::rank);
        if rank(a) >= rank(b) { [a, b] } else { [b, a] }
    };
    for &node in order.iter().rev() {
        if let Some(kids) = tree.kids(node) {
            let [large, small] = larger(&bases, kids);
            let mut sum = bases[large].clone().unwrap_or_else(|| algebra.echelon(1));
            let before = sum.work();
            if let Some(small) = &bases[small] {
                for row in small.rows() {
                    sum.insert(row);
                }
            }
            algebra.work += sum.work() - before + (sum.rank() * words) as u64;
            bases[node] = Some(sum);
        }
    }

    let mut exposed = vec![Space::empty(words); bases.len()];
    let mut row = vec![0u64; 3 * words];
    for &node in &order {
        let Some(kids) = tree.kids(node) else {
            continue;
        };
        let [large, small] = larger(&bases, kids);
        let (Some(mut modulus), Some(inserted)) = (bases[large].take(), bases[small].take()) else {
            continue;
        };
        let before = modulus.work();
        let mut pairs = algebra.echelon(3);
        let own = inserted.rows().map(|r| (r, true));
        for (form, own) in own.chain(exposed[node].rows().map(|r| (r, false))) {
            row[..words].copy_from_slice(form);
            modulus.reduce(&mut row[..words]);
            row[words..2 * words].copy_from_slice(form);
            row[2 * words..].fill(0);
            if own {
                row[2 * words..].copy_from_slice(form);
            }
            pairs.insert(&row);
        }
        algebra.work += modulus.work() - before;
        algebra.settle(&pairs);
        let mut of_large = algebra.echelon(1);
        let mut of_small = algebra.echelon(1);
        for pair in pairs.rows() {
            if pair[..words].iter().all(|&w| w == 0) {
                of_large.insert(&pair[words..2 * words]);
                of_small.insert(&pair[2 * words..]);
            }
        }
        for (kid, basis) in [(large, of_large), (small, of_small)] {
            algebra.settle(&basis);
            for r in basis.rows() {
                exposed[kid].push(r);
            }
        }
        bases[large] = Some(modulus);
        bases[small] = Some(inserted);
        bases[node] = None;
    }
    exposed
}

pub(super) struct Found {
    pub(super) ranked: Ranked,
    /// Smallest width over the elimination orders tried.
    pub(super) width: usize,
}

/// Search the trees over `spans`. Each of `frames` is one way to read the factors as
/// scopes of variables, and any of them yields valid trees.
pub(super) fn search(
    spans: &[Space],
    frames: &[&Scopes],
    limits: &ParityLimits,
    algebra: &mut Algebra,
) -> Found {
    let (restarts, budget) = (limits.restarts, limits.search_work);
    let mut rng = ChaCha8Rng::seed_from_u64(SEARCH_SEED);
    let mut width = usize::MAX;
    let mut kept: Vec<Ranked> = Vec::new();
    let starts = frames.len() * 2;
    for start in 0..starts + restarts {
        if start > 0 && algebra.work >= budget / 2 {
            break;
        }
        let scopes = frames[start % starts / 2];
        let rule = [Rule::Degree, Rule::Fill][start % 2];
        let tie: Vec<u32> = (0..scopes.vars)
            .map(|_| if start < starts { 0 } else { rng.random() })
            .collect();
        let (order, reached) = eliminate(scopes, rule, &tie, &mut algebra.work);
        width = width.min(reached);
        let ranked = Ranked::new(Tree::from_order(scopes, &order), spans, algebra);
        if let Err(at) = kept.binary_search_by_key(&ranked.work, |k| k.work) {
            kept.insert(at, ranked);
            kept.truncate(DESCENTS);
        }
    }
    for ranked in &mut kept {
        ranked.descend(algebra, budget);
    }
    let best = (0..kept.len())
        .min_by_key(|&i| (kept[i].work, i))
        .unwrap_or(0);
    Found {
        ranked: kept.swap_remove(best),
        width,
    }
}
