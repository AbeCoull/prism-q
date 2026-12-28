//! Elimination orders of the binary variables in a folded cone.

use super::plan::pow2;
use crate::engines::unified_pauli::quotient::gf2::set_bits;
use crate::rng::splitmix64;

/// Undirected graph over the variables as bit rows, shrunk one variable at a time.
#[derive(Clone)]
struct Elimination {
    words: usize,
    rows: Vec<u64>,
    alive: Vec<bool>,
    /// Edges missing between the neighbors of a variable, and how many neighbors it has.
    cost: Vec<(u32, u32)>,
}

impl Elimination {
    fn new(num_vars: usize, pairs: impl Iterator<Item = (u32, u32)>) -> Self {
        let words = num_vars.div_ceil(64).max(1);
        let mut state = Self {
            words,
            rows: vec![0; words * num_vars],
            alive: vec![true; num_vars],
            cost: vec![(0, 0); num_vars],
        };
        for (a, b) in pairs {
            state.set(a as usize, b as usize);
            state.set(b as usize, a as usize);
        }
        for v in 0..num_vars {
            state.cost[v] = state.price(v);
        }
        state
    }

    fn set(&mut self, a: usize, b: usize) {
        self.rows[a * self.words + b / 64] |= 1 << (b % 64);
    }

    fn row(&self, v: usize) -> &[u64] {
        &self.rows[v * self.words..(v + 1) * self.words]
    }

    fn price(&self, v: usize) -> (u32, u32) {
        let around = self.row(v);
        let degree: u32 = around.iter().map(|w| w.count_ones()).sum();
        let mut missing = 0;
        for j in set_bits(around) {
            let known: u32 = around
                .iter()
                .zip(self.row(j))
                .map(|(a, b)| (a & b).count_ones())
                .sum();
            missing += degree - 1 - known;
        }
        (missing / 2, degree)
    }

    fn eliminate(&mut self, v: usize, scope: &mut Vec<u32>) {
        scope.clear();
        scope.extend(set_bits(self.row(v)).map(|j| j as u32));
        self.alive[v] = false;
        let around = self.row(v).to_vec();
        for &j in scope.iter() {
            let j = j as usize;
            let row = &mut self.rows[j * self.words..(j + 1) * self.words];
            for (r, a) in row.iter_mut().zip(&around) {
                *r |= a;
            }
            row[j / 64] &= !(1 << (j % 64));
            row[v / 64] &= !(1 << (v % 64));
        }
        if self.cost[v].0 > 0 {
            // New edges among the neighbors lower the price of any variable that sees two.
            let mut touched = vec![0u64; self.words];
            for &j in scope.iter() {
                for (t, r) in touched.iter_mut().zip(self.row(j as usize)) {
                    *t |= r;
                }
            }
            for w in set_bits(&touched).collect::<Vec<_>>() {
                self.cost[w] = self.price(w);
            }
        }
        for &j in scope.iter() {
            self.cost[j as usize] = self.price(j as usize);
        }
    }
}

/// An order and the variables each elimination leaves behind.
#[derive(Debug, Clone, Default)]
pub(super) struct Order {
    pub(super) sequence: Vec<u32>,
    pub(super) scopes: Vec<Vec<u32>>,
    /// Entries read over all eliminations, `2^(scope + 1)` each, saturating.
    pub(super) work: u128,
}

fn draw(state: &mut u64) -> u64 {
    let out = splitmix64(*state);
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    out
}

/// Eliminate greedily, giving up once the work reaches `cap`.
fn greedy(
    mut state: Elimination,
    mut order: Order,
    restart: u64,
    cap: Option<u128>,
) -> Option<Order> {
    let mut seed = restart;
    let by_degree = restart % 4 == 3;
    let mut alive: Vec<u32> = (0..state.alive.len() as u32)
        .filter(|&v| state.alive[v as usize])
        .collect();
    let mut scope = Vec::new();
    while !alive.is_empty() {
        let mut best = (u64::MAX, u64::MAX, 0);
        for (slot, &v) in alive.iter().enumerate() {
            let (fill, degree) = state.cost[v as usize];
            let (first, second) = if by_degree {
                (degree, fill)
            } else {
                (fill, degree)
            };
            let price = u64::from(first) << 32 | u64::from(second);
            if price < best.0 {
                best = (price, tie(restart, v, &mut seed), slot);
            } else if price == best.0 {
                let rank = tie(restart, v, &mut seed);
                if rank < best.1 {
                    best = (price, rank, slot);
                }
            }
        }
        let v = alive.swap_remove(best.2);
        state.eliminate(v as usize, &mut scope);
        order.work = order.work.saturating_add(pow2(scope.len() + 1));
        if cap.is_some_and(|cap| order.work >= cap) {
            return None;
        }
        order.sequence.push(v);
        order.scopes.push(scope.clone());
    }
    Some(order)
}

/// The first restart breaks ties towards the latest variable, the others at random.
fn tie(restart: u64, v: u32, seed: &mut u64) -> u64 {
    if restart == 0 {
        u64::from(u32::MAX - v)
    } else {
        draw(seed)
    }
}

/// Cheapest of `restarts` greedy orders over variables joined by `pairs`.
///
/// Variables with at most two neighbors go first in every one: eliminating them never
/// raises the treewidth past two.
pub(super) fn search(
    num_vars: usize,
    pairs: impl Iterator<Item = (u32, u32)>,
    restarts: usize,
    seed: u64,
) -> Order {
    let mut state = Elimination::new(num_vars, pairs);
    let mut prefix = Order::default();
    let mut ready: Vec<u32> = (0..num_vars as u32)
        .filter(|&v| state.cost[v as usize].1 <= 2)
        .collect();
    let mut scope = Vec::new();
    while let Some(v) = ready.pop() {
        if !state.alive[v as usize] || state.cost[v as usize].1 > 2 {
            continue;
        }
        state.eliminate(v as usize, &mut scope);
        prefix.work += pow2(scope.len() + 1);
        ready.extend(scope.iter().filter(|&&j| state.cost[j as usize].1 <= 2));
        prefix.sequence.push(v);
        prefix.scopes.push(scope.clone());
    }
    let mut best = greedy(state.clone(), prefix.clone(), 0, None).expect("no cap to pass");
    let mut stream = seed;
    for restart in 1..restarts.max(1) as u64 {
        // The low bits pick the pricing rule and must survive the draw.
        let start = (draw(&mut stream) & !3) | (restart & 3);
        if let Some(order) = greedy(state.clone(), prefix.clone(), start.max(1), Some(best.work)) {
            best = order;
        }
    }
    best
}
