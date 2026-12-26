//! Multilevel hypergraph coarsening, initial bipartitioning, and FM refinement
//! for tensor-network contraction planning.

use std::cmp::Reverse;

use rand::RngExt;
use rand_chacha::ChaCha8Rng;
use smallvec::SmallVec;

use super::reconf::DpScratch;

const COARSE_TARGET: usize = 24;
const MAX_FM_PASSES: usize = 6;
const FM_NO_IMPROVE_LIMIT: usize = 12;

#[derive(Clone, Copy)]
pub(super) struct TrialConfig {
    pub(super) imbalance: f64,
    pub(super) ext_mode: u8,
}

#[derive(Default)]
pub(super) struct WeightedGraph {
    pub(super) n: usize,
    pub(super) node_weight: Vec<u32>,
    pub(super) ext_weight: Vec<i64>,
    pub(super) adj_start: Vec<usize>,
    pub(super) adj_to: Vec<usize>,
    pub(super) adj_w: Vec<i64>,
}

impl WeightedGraph {
    pub(super) fn fill_from_edge_lists<E: AsRef<[(usize, i64)]>>(&mut self, n: usize, edges: &[E]) {
        self.n = n;
        self.adj_start.clear();
        self.adj_start.reserve(n + 1);
        let mut total_edges = 0usize;
        for list in &edges[..n] {
            self.adj_start.push(total_edges);
            total_edges += list.as_ref().len();
        }
        self.adj_start.push(total_edges);
        self.adj_to.clear();
        self.adj_w.clear();
        self.adj_to.reserve(total_edges);
        self.adj_w.reserve(total_edges);
        for list in &edges[..n] {
            for &(to, w) in list.as_ref() {
                self.adj_to.push(to);
                self.adj_w.push(w);
            }
        }
    }

    #[inline]
    pub(super) fn neighbors(&self, u: usize) -> impl Iterator<Item = (usize, i64)> + '_ {
        let range = self.adj_start[u]..self.adj_start[u + 1];
        self.adj_to[range.clone()]
            .iter()
            .copied()
            .zip(self.adj_w[range].iter().copied())
    }
}

#[derive(Default)]
struct FmScratch {
    deg_same: Vec<i64>,
    deg_other: Vec<i64>,
    locked: Vec<bool>,
    moves: Vec<usize>,
    active: Vec<usize>,
    active_pos: Vec<usize>,
}

impl FmScratch {
    #[inline]
    fn add_active(&mut self, v: usize) {
        if self.active_pos[v] == usize::MAX {
            self.active_pos[v] = self.active.len();
            self.active.push(v);
        }
    }

    #[inline]
    fn remove_active(&mut self, v: usize) {
        let pos = self.active_pos[v];
        if pos != usize::MAX {
            let last = self.active.pop().expect("active vertex is present");
            if pos < self.active.len() {
                self.active[pos] = last;
                self.active_pos[last] = pos;
            }
            self.active_pos[v] = usize::MAX;
        }
    }
}

/// Reusable scratch buffers shared across recursive bipartition calls.
pub(super) struct PartitionScratch {
    pub(super) pos: Vec<usize>,
    pub(super) ic_visited: Vec<bool>,
    pub(super) ic_stack: Vec<usize>,
    pub(super) root_graph: WeightedGraph,
    pub(super) adj_tmp: Vec<SmallVec<[(usize, i64); 6]>>,
    pub(super) dp: Box<DpScratch>,
    levels: Vec<WeightedGraph>,
    maps: Vec<Vec<usize>>,
    coarsen_order: Vec<usize>,
    coarsen_adj: Vec<SmallVec<[(usize, i64); 8]>>,
    sides_a: Vec<u8>,
    sides_b: Vec<u8>,
    bfs_queue: Vec<usize>,
    bfs_d0: Vec<u32>,
    bfs_ds: Vec<u32>,
    bfs_dt: Vec<u32>,
    bfs_dm: Vec<u32>,
    bfs_ds2: Vec<u32>,
    order_buf: Vec<usize>,
    in_left: Vec<bool>,
    deg_left: Vec<i64>,
    deg_right: Vec<i64>,
    ggg_order: Vec<usize>,
    ggg_frontier: Vec<usize>,
    ggg_in_frontier: Vec<bool>,
    cand_sides: Vec<u8>,
    fm: FmScratch,
}

impl PartitionScratch {
    pub(super) fn new(core_slots_len: usize) -> Self {
        Self {
            pos: vec![usize::MAX; core_slots_len],
            ic_visited: Vec::new(),
            ic_stack: Vec::new(),
            root_graph: WeightedGraph::default(),
            adj_tmp: Vec::new(),
            dp: Box::new(DpScratch::default()),
            levels: Vec::new(),
            maps: Vec::new(),
            coarsen_order: Vec::new(),
            coarsen_adj: Vec::new(),
            sides_a: Vec::new(),
            sides_b: Vec::new(),
            bfs_queue: Vec::new(),
            bfs_d0: Vec::new(),
            bfs_ds: Vec::new(),
            bfs_dt: Vec::new(),
            bfs_dm: Vec::new(),
            bfs_ds2: Vec::new(),
            order_buf: Vec::new(),
            in_left: Vec::new(),
            deg_left: Vec::new(),
            deg_right: Vec::new(),
            ggg_order: Vec::new(),
            ggg_frontier: Vec::new(),
            ggg_in_frontier: Vec::new(),
            cand_sides: Vec::new(),
            fm: FmScratch::default(),
        }
    }
}

#[inline(always)]
fn partition_objective(cut: i64, ext0: i64, ext1: i64, ext_mode: u8) -> i64 {
    match ext_mode {
        0 => (cut + ext0.max(ext1)) * 8 + cut,
        1 => (cut + ext0.max(ext1)) * 8 + (ext0 - ext1).abs() * 2 + cut,
        _ => cut * 8 + ext0.max(ext1),
    }
}

fn balance_bounds(total_w: u32, imbalance: f64) -> (u32, u32) {
    let half = (total_w as f64) * 0.5;
    let max_w =
        ((half * (1.0 + imbalance)).ceil() as u32).clamp(1, total_w.saturating_sub(1).max(1));
    let min_w = total_w.saturating_sub(max_w).max(1);
    (min_w.min(max_w), max_w)
}

/// Bipartition `scratch.root_graph` via multilevel coarsening and FM refinement,
/// returning a slice of side assignments (`0` or `1`) of length `root_graph.n`.
pub(super) fn bipartition_multilevel<'a>(
    scratch: &'a mut PartitionScratch,
    cfg: TrialConfig,
    rng: &mut ChaCha8Rng,
) -> &'a [u8] {
    let root_n = scratch.root_graph.n;
    let total_w: u32 = scratch.root_graph.node_weight[..root_n].iter().sum();
    let (min_w, max_w) = balance_bounds(total_w, cfg.imbalance);
    let max_super_w = (total_w / 6).max(2).min((max_w / 2).max(1));

    let mut level_count = 0usize;
    if root_n > COARSE_TARGET {
        loop {
            if scratch.levels.len() <= level_count {
                scratch.levels.push(WeightedGraph::default());
            }
            if scratch.maps.len() <= level_count {
                scratch.maps.push(Vec::new());
            }
            let coarsened = if level_count == 0 {
                coarsen_graph(
                    &scratch.root_graph,
                    max_super_w,
                    rng,
                    &mut scratch.coarsen_order,
                    &mut scratch.coarsen_adj,
                    &mut scratch.levels[0],
                    &mut scratch.maps[0],
                )
            } else {
                let (prev_slice, cur_slice) = scratch.levels.split_at_mut(level_count);
                coarsen_graph(
                    &prev_slice[level_count - 1],
                    max_super_w,
                    rng,
                    &mut scratch.coarsen_order,
                    &mut scratch.coarsen_adj,
                    &mut cur_slice[0],
                    &mut scratch.maps[level_count],
                )
            };
            if !coarsened {
                break;
            }
            let next_n = scratch.levels[level_count].n;
            level_count += 1;
            if next_n <= COARSE_TARGET {
                break;
            }
        }
    }

    let coarsest: &WeightedGraph = if level_count == 0 {
        &scratch.root_graph
    } else {
        &scratch.levels[level_count - 1]
    };
    initial_bipartition(
        coarsest,
        min_w,
        max_w,
        cfg.ext_mode,
        rng,
        &mut scratch.bfs_queue,
        &mut scratch.bfs_d0,
        &mut scratch.bfs_ds,
        &mut scratch.bfs_dt,
        &mut scratch.bfs_dm,
        &mut scratch.bfs_ds2,
        &mut scratch.order_buf,
        &mut scratch.in_left,
        &mut scratch.deg_left,
        &mut scratch.deg_right,
        &mut scratch.ggg_order,
        &mut scratch.ggg_frontier,
        &mut scratch.ggg_in_frontier,
        &mut scratch.cand_sides,
        &mut scratch.sides_a,
        &mut scratch.fm,
    );

    for depth in (0..level_count).rev() {
        let fine: &WeightedGraph = if depth == 0 {
            &scratch.root_graph
        } else {
            &scratch.levels[depth - 1]
        };
        let map = &scratch.maps[depth];
        scratch.sides_b.clear();
        scratch.sides_b.resize(fine.n, 0);
        for (u, &coarse_u) in map[..fine.n].iter().enumerate() {
            scratch.sides_b[u] = scratch.sides_a[coarse_u];
        }
        fm_refine(
            fine,
            &mut scratch.sides_b,
            min_w,
            max_w,
            cfg.ext_mode,
            &mut scratch.fm,
        );
        std::mem::swap(&mut scratch.sides_a, &mut scratch.sides_b);
    }

    &scratch.sides_a[..root_n]
}

fn coarsen_graph(
    g: &WeightedGraph,
    max_super_w: u32,
    rng: &mut ChaCha8Rng,
    order: &mut Vec<usize>,
    c_adj: &mut Vec<SmallVec<[(usize, i64); 8]>>,
    out_g: &mut WeightedGraph,
    map: &mut Vec<usize>,
) -> bool {
    order.clear();
    order.extend(0..g.n);
    for i in (1..g.n).rev() {
        let j = rng.random_range(0..=i);
        order.swap(i, j);
    }

    map.clear();
    map.resize(g.n, usize::MAX);
    let mut coarse_n = 0usize;
    for &u in order.iter() {
        if map[u] != usize::MAX {
            continue;
        }
        let wu = g.node_weight[u];
        let mut best_v = usize::MAX;
        let mut best_score = i64::MIN;
        for (v, w) in g.neighbors(u) {
            if map[v] != usize::MAX {
                continue;
            }
            let combined = wu + g.node_weight[v];
            if combined > max_super_w {
                continue;
            }
            let score = (w.max(1) * 1024) / (combined as i64);
            if score > best_score || (score == best_score && v < best_v) {
                best_score = score;
                best_v = v;
            }
        }
        let cid = coarse_n;
        coarse_n += 1;
        map[u] = cid;
        if best_v != usize::MAX {
            map[best_v] = cid;
        }
    }

    if coarse_n * 100 > g.n * 85 {
        return false;
    }

    out_g.node_weight.clear();
    out_g.node_weight.resize(coarse_n, 0);
    out_g.ext_weight.clear();
    out_g.ext_weight.resize(coarse_n, 0);
    if c_adj.len() < coarse_n {
        c_adj.resize_with(coarse_n, SmallVec::new);
    }
    for list in &mut c_adj[..coarse_n] {
        list.clear();
    }

    for u in 0..g.n {
        let cu = map[u];
        out_g.node_weight[cu] += g.node_weight[u];
        out_g.ext_weight[cu] += g.ext_weight[u];
        for (v, w) in g.neighbors(u) {
            let cv = map[v];
            if cu != cv {
                c_adj[cu].push((cv, w));
            }
        }
    }

    for list in &mut c_adj[..coarse_n] {
        if list.len() > 1 {
            list.sort_unstable_by_key(|&(v, _)| v);
            let mut write = 0usize;
            for read in 0..list.len() {
                if write > 0 && list[write - 1].0 == list[read].0 {
                    list[write - 1].1 += list[read].1;
                } else {
                    list[write] = list[read];
                    write += 1;
                }
            }
            list.truncate(write);
        }
    }

    out_g.fill_from_edge_lists(coarse_n, c_adj);
    true
}

fn bfs_distances(g: &WeightedGraph, start: usize, queue: &mut Vec<usize>, dist: &mut Vec<u32>) {
    dist.clear();
    dist.resize(g.n, u32::MAX);
    queue.clear();
    dist[start] = 0;
    queue.push(start);
    let mut head = 0usize;
    while head < queue.len() {
        let u = queue[head];
        head += 1;
        let next_d = dist[u] + 1;
        for (v, _) in g.neighbors(u) {
            if dist[v] == u32::MAX {
                dist[v] = next_d;
                queue.push(v);
            }
        }
    }
}

fn farthest_vertex(dist: &[u32]) -> usize {
    let mut best = 0usize;
    let mut best_d = 0u32;
    for (v, &d) in dist.iter().enumerate() {
        if d != u32::MAX && d > best_d {
            best_d = d;
            best = v;
        }
    }
    best
}

#[allow(clippy::too_many_arguments)]
fn best_prefix_partition(
    g: &WeightedGraph,
    order: &[usize],
    min_w: u32,
    max_w: u32,
    ext_mode: u8,
    total_w: u32,
    total_ext: i64,
    in_left: &mut Vec<bool>,
    sides: &mut Vec<u8>,
) {
    in_left.clear();
    in_left.resize(g.n, false);
    let mut w0 = 0u32;
    let mut ext0 = 0i64;
    let mut cut = 0i64;

    let mut best_k = 1usize;
    let mut best_balanced = false;
    let mut best_obj = i64::MAX;
    let mut best_imbalance = u32::MAX;

    for (idx, &u) in order.iter().enumerate() {
        if idx + 1 == g.n {
            break;
        }
        in_left[u] = true;
        w0 += g.node_weight[u];
        ext0 += g.ext_weight[u];
        for (v, w) in g.neighbors(u) {
            if in_left[v] {
                cut -= w;
            } else {
                cut += w;
            }
        }
        let ext1 = total_ext - ext0;
        let balanced = w0 >= min_w && w0 <= max_w;
        let obj = partition_objective(cut, ext0, ext1, ext_mode);
        let imb = w0.abs_diff(total_w / 2);
        let better = if balanced != best_balanced {
            balanced
        } else if balanced {
            obj < best_obj
        } else {
            imb < best_imbalance || (imb == best_imbalance && obj < best_obj)
        };
        if better {
            best_balanced = balanced;
            best_obj = obj;
            best_imbalance = imb;
            best_k = idx + 1;
        }
    }

    sides.clear();
    sides.resize(g.n, 1);
    for &u in &order[..best_k] {
        sides[u] = 0;
    }
}

#[allow(clippy::too_many_arguments)]
fn greedy_graph_growing(
    g: &WeightedGraph,
    seed: usize,
    min_w: u32,
    max_w: u32,
    ext_mode: u8,
    total_w: u32,
    total_ext: i64,
    in_left: &mut Vec<bool>,
    deg_left: &mut Vec<i64>,
    deg_right: &mut Vec<i64>,
    order: &mut Vec<usize>,
    frontier: &mut Vec<usize>,
    in_frontier: &mut Vec<bool>,
    sides: &mut Vec<u8>,
) {
    in_left.clear();
    in_left.resize(g.n, false);
    deg_left.clear();
    deg_left.resize(g.n, 0);
    deg_right.clear();
    deg_right.resize(g.n, 0);
    for (u, dr_slot) in deg_right.iter_mut().enumerate().take(g.n) {
        let mut dr = 0i64;
        for (_, w) in g.neighbors(u) {
            dr += w;
        }
        *dr_slot = dr;
    }

    order.clear();
    frontier.clear();
    in_frontier.clear();
    in_frontier.resize(g.n, false);
    let mut w0 = 0u32;
    let mut ext0 = 0i64;
    let mut cut = 0i64;

    let add_vertex = |u: usize,
                      in_left: &mut [bool],
                      deg_left: &mut [i64],
                      deg_right: &mut [i64],
                      frontier: &mut Vec<usize>,
                      in_frontier: &mut [bool],
                      w0: &mut u32,
                      ext0: &mut i64,
                      cut: &mut i64| {
        in_left[u] = true;
        in_frontier[u] = false;
        *w0 += g.node_weight[u];
        *ext0 += g.ext_weight[u];
        *cut += deg_right[u] - deg_left[u];
        for (v, w) in g.neighbors(u) {
            deg_left[v] += w;
            deg_right[v] -= w;
            if !in_left[v] && !in_frontier[v] {
                in_frontier[v] = true;
                frontier.push(v);
            }
        }
    };

    add_vertex(
        seed,
        in_left,
        deg_left,
        deg_right,
        frontier,
        in_frontier,
        &mut w0,
        &mut ext0,
        &mut cut,
    );
    order.push(seed);

    let mut best_k = 1usize;
    let mut best_balanced = w0 >= min_w && w0 <= max_w;
    let mut best_obj = partition_objective(cut, ext0, total_ext - ext0, ext_mode);
    let mut best_imb = w0.abs_diff(total_w / 2);

    while order.len() + 1 < g.n && w0 < max_w {
        let best_v = if !frontier.is_empty() {
            let mut best_pos = 0usize;
            let mut best_cand = usize::MAX;
            let mut best_v_obj = i64::MAX;
            for (pos, &v) in frontier.iter().enumerate() {
                let ncut = cut + deg_right[v] - deg_left[v];
                let next0 = ext0 + g.ext_weight[v];
                let nobj = partition_objective(ncut, next0, total_ext - next0, ext_mode);
                if (nobj, v) < (best_v_obj, best_cand) {
                    best_v_obj = nobj;
                    best_cand = v;
                    best_pos = pos;
                }
            }
            frontier.swap_remove(best_pos)
        } else {
            let mut best_cand = usize::MAX;
            let mut best_v_obj = i64::MAX;
            for v in 0..g.n {
                if in_left[v] {
                    continue;
                }
                let ncut = cut + deg_right[v] - deg_left[v];
                let next0 = ext0 + g.ext_weight[v];
                let nobj = partition_objective(ncut, next0, total_ext - next0, ext_mode);
                if nobj < best_v_obj {
                    best_v_obj = nobj;
                    best_cand = v;
                }
            }
            best_cand
        };
        if best_v == usize::MAX {
            break;
        }
        add_vertex(
            best_v,
            in_left,
            deg_left,
            deg_right,
            frontier,
            in_frontier,
            &mut w0,
            &mut ext0,
            &mut cut,
        );
        order.push(best_v);

        let balanced = w0 >= min_w && w0 <= max_w;
        let obj = partition_objective(cut, ext0, total_ext - ext0, ext_mode);
        let imb = w0.abs_diff(total_w / 2);
        let better = if balanced != best_balanced {
            balanced
        } else if balanced {
            obj < best_obj
        } else {
            imb < best_imb || (imb == best_imb && obj < best_obj)
        };
        if better {
            best_balanced = balanced;
            best_obj = obj;
            best_imb = imb;
            best_k = order.len();
        }
    }

    sides.clear();
    sides.resize(g.n, 1);
    for &u in &order[..best_k] {
        sides[u] = 0;
    }
}

#[allow(clippy::too_many_arguments)]
fn initial_bipartition(
    g: &WeightedGraph,
    min_w: u32,
    max_w: u32,
    ext_mode: u8,
    rng: &mut ChaCha8Rng,
    bfs_queue: &mut Vec<usize>,
    d0: &mut Vec<u32>,
    ds: &mut Vec<u32>,
    dt: &mut Vec<u32>,
    dm: &mut Vec<u32>,
    ds2: &mut Vec<u32>,
    order_buf: &mut Vec<usize>,
    in_left: &mut Vec<bool>,
    deg_left: &mut Vec<i64>,
    deg_right: &mut Vec<i64>,
    ggg_order: &mut Vec<usize>,
    ggg_frontier: &mut Vec<usize>,
    ggg_in_frontier: &mut Vec<bool>,
    cand_sides: &mut Vec<u8>,
    best_sides: &mut Vec<u8>,
    fm: &mut FmScratch,
) {
    let total_w: u32 = g.node_weight[..g.n].iter().sum();
    let total_ext: i64 = g.ext_weight[..g.n].iter().sum();

    bfs_distances(g, 0, bfs_queue, d0);
    let s = farthest_vertex(d0);
    bfs_distances(g, s, bfs_queue, ds);
    let t = farthest_vertex(ds);
    bfs_distances(g, t, bfs_queue, dt);

    let mid_seed = (0..g.n)
        .max_by_key(|&v| {
            let a = if ds[v] == u32::MAX { 0 } else { ds[v] };
            let b = if dt[v] == u32::MAX { 0 } else { dt[v] };
            (a.min(b), Reverse(v))
        })
        .unwrap_or(0);
    bfs_distances(g, mid_seed, bfs_queue, dm);
    let s2 = farthest_vertex(dm);
    bfs_distances(g, s2, bfs_queue, ds2);

    let r_seed = rng.random_range(0..g.n);

    let mut best_eval = (false, i64::MAX, i64::MAX);
    let mut have_best = false;

    let mut consider = |cand: &mut Vec<u8>, best: &mut Vec<u8>, fm: &mut FmScratch| {
        if have_best && cand[..g.n] == best[..g.n] {
            return;
        }
        let eval = fm_refine(g, cand, min_w, max_w, ext_mode, fm);
        let better = if !have_best {
            true
        } else if eval.0 != best_eval.0 {
            eval.0
        } else {
            (eval.1, eval.2) < (best_eval.1, best_eval.2)
        };
        if better {
            best_eval = eval;
            have_best = true;
            std::mem::swap(cand, best);
        }
    };

    // Candidate 0: geodesic difference sweep between s and t.
    order_buf.clear();
    order_buf.extend(0..g.n);
    order_buf.sort_by_key(|&v| {
        let a = if ds[v] == u32::MAX {
            i64::MAX / 4
        } else {
            ds[v] as i64
        };
        let b = if dt[v] == u32::MAX {
            i64::MAX / 4
        } else {
            dt[v] as i64
        };
        (a - b, a, v)
    });
    best_prefix_partition(
        g, order_buf, min_w, max_w, ext_mode, total_w, total_ext, in_left, cand_sides,
    );
    consider(cand_sides, best_sides, fm);

    // Candidate 1: BFS sweep from orthogonal peripheral vertex s2.
    order_buf.clear();
    order_buf.extend(0..g.n);
    order_buf.sort_by_key(|&v| (ds2[v], v));
    best_prefix_partition(
        g, order_buf, min_w, max_w, ext_mode, total_w, total_ext, in_left, cand_sides,
    );
    consider(cand_sides, best_sides, fm);

    // Candidate 2: greedy graph growing from s.
    greedy_graph_growing(
        g,
        s,
        min_w,
        max_w,
        ext_mode,
        total_w,
        total_ext,
        in_left,
        deg_left,
        deg_right,
        ggg_order,
        ggg_frontier,
        ggg_in_frontier,
        cand_sides,
    );
    consider(cand_sides, best_sides, fm);

    // Candidate 3: greedy graph growing from random seed.
    greedy_graph_growing(
        g,
        r_seed,
        min_w,
        max_w,
        ext_mode,
        total_w,
        total_ext,
        in_left,
        deg_left,
        deg_right,
        ggg_order,
        ggg_frontier,
        ggg_in_frontier,
        cand_sides,
    );
    consider(cand_sides, best_sides, fm);

    // Candidate 4: random permutation prefix sweep.
    order_buf.clear();
    order_buf.extend(0..g.n);
    for i in (1..g.n).rev() {
        let j = rng.random_range(0..=i);
        order_buf.swap(i, j);
    }
    best_prefix_partition(
        g, order_buf, min_w, max_w, ext_mode, total_w, total_ext, in_left, cand_sides,
    );
    consider(cand_sides, best_sides, fm);
}

struct FmCounters {
    w0: u32,
    ext0: i64,
    ext1: i64,
    cut: i64,
}

impl FmCounters {
    fn init(g: &WeightedGraph, sides: &[u8], fm: &mut FmScratch) -> Self {
        let n = g.n;
        fm.deg_same.clear();
        fm.deg_same.resize(n, 0);
        fm.deg_other.clear();
        fm.deg_other.resize(n, 0);
        let mut w0 = 0u32;
        let mut ext0 = 0i64;
        let mut ext1 = 0i64;
        let mut cut_twice = 0i64;

        for u in 0..n {
            let su = sides[u];
            if su == 0 {
                w0 += g.node_weight[u];
                ext0 += g.ext_weight[u];
            } else {
                ext1 += g.ext_weight[u];
            }
            let mut same = 0i64;
            let mut other = 0i64;
            for (v, w) in g.neighbors(u) {
                if su == sides[v] {
                    same += w;
                } else {
                    other += w;
                }
            }
            fm.deg_same[u] = same;
            fm.deg_other[u] = other;
            cut_twice += other;
        }
        Self {
            w0,
            ext0,
            ext1,
            cut: cut_twice / 2,
        }
    }

    #[inline]
    fn flip_and_lock(&mut self, g: &WeightedGraph, sides: &mut [u8], fm: &mut FmScratch, u: usize) {
        let wu = g.node_weight[u];
        let eu = g.ext_weight[u];
        if sides[u] == 0 {
            sides[u] = 1;
            self.w0 -= wu;
            self.ext0 -= eu;
            self.ext1 += eu;
        } else {
            sides[u] = 0;
            self.w0 += wu;
            self.ext0 += eu;
            self.ext1 -= eu;
        }
        self.cut += fm.deg_same[u] - fm.deg_other[u];
        std::mem::swap(&mut fm.deg_same[u], &mut fm.deg_other[u]);
        fm.locked[u] = true;
        fm.remove_active(u);
        let new_side = sides[u];
        let start = g.adj_start[u];
        let end = g.adj_start[u + 1];
        for idx in start..end {
            let v = g.adj_to[idx];
            let w = g.adj_w[idx];
            if sides[v] == new_side {
                fm.deg_same[v] += w;
                fm.deg_other[v] -= w;
                if !fm.locked[v] && fm.deg_other[v] == 0 && g.ext_weight[v] == 0 {
                    fm.remove_active(v);
                }
            } else {
                fm.deg_same[v] -= w;
                fm.deg_other[v] += w;
                if !fm.locked[v] && fm.deg_other[v] > 0 {
                    fm.add_active(v);
                }
            }
        }
    }

    #[inline]
    fn flip_rollback(&mut self, g: &WeightedGraph, sides: &mut [u8], fm: &mut FmScratch, u: usize) {
        let wu = g.node_weight[u];
        let eu = g.ext_weight[u];
        if sides[u] == 0 {
            sides[u] = 1;
            self.w0 -= wu;
            self.ext0 -= eu;
            self.ext1 += eu;
        } else {
            sides[u] = 0;
            self.w0 += wu;
            self.ext0 += eu;
            self.ext1 -= eu;
        }
        self.cut += fm.deg_same[u] - fm.deg_other[u];
        std::mem::swap(&mut fm.deg_same[u], &mut fm.deg_other[u]);
        let new_side = sides[u];
        let start = g.adj_start[u];
        let end = g.adj_start[u + 1];
        for idx in start..end {
            let v = g.adj_to[idx];
            let w = g.adj_w[idx];
            if sides[v] == new_side {
                fm.deg_same[v] += w;
                fm.deg_other[v] -= w;
            } else {
                fm.deg_same[v] -= w;
                fm.deg_other[v] += w;
            }
        }
    }
}

/// Refine `sides` in place using active boundary Fiduccia-Mattheyses passes and
/// return `(balanced, objective, cut)` of the resulting partition.
fn fm_refine(
    g: &WeightedGraph,
    sides: &mut [u8],
    min_w: u32,
    max_w: u32,
    ext_mode: u8,
    fm: &mut FmScratch,
) -> (bool, i64, i64) {
    let n = g.n;
    let mut state = FmCounters::init(g, sides, fm);
    if n <= 2 {
        let balanced = state.w0 >= min_w && state.w0 <= max_w;
        let obj = partition_objective(state.cut, state.ext0, state.ext1, ext_mode);
        return (balanced, obj, state.cut);
    }

    let total_w: u32 = g.node_weight[..n].iter().sum();
    let total_ext: i64 = state.ext0 + state.ext1;
    let max_moves = if n > 64 { 64 } else { n };
    fm.locked.clear();
    fm.locked.resize(n, false);
    fm.active_pos.clear();
    fm.active_pos.resize(n, usize::MAX);

    let mut final_balanced = state.w0 >= min_w && state.w0 <= max_w;
    let mut final_obj = partition_objective(state.cut, state.ext0, state.ext1, ext_mode);
    let mut final_cut = state.cut;

    for pass in 0..MAX_FM_PASSES {
        fm.locked[..n].fill(false);
        fm.moves.clear();
        fm.active.clear();
        fm.active_pos[..n].fill(usize::MAX);
        for v in 0..n {
            if fm.deg_other[v] > 0 || g.ext_weight[v] > 0 {
                fm.active_pos[v] = fm.active.len();
                fm.active.push(v);
            }
        }

        let mut best_balanced = final_balanced;
        let mut best_obj = final_obj;
        let mut best_cut = final_cut;
        let mut best_step = 0usize;
        let mut no_improve = 0usize;

        for _ in 0..max_moves {
            let cur_balanced = state.w0 >= min_w && state.w0 <= max_w;
            let mut pick = usize::MAX;
            let mut pick_obj = i64::MAX;
            let mut pick_cut = i64::MAX;

            if cur_balanced {
                let slack0 = state.w0 - min_w;
                let slack1 = max_w - state.w0;
                let cur_cut = state.cut;
                let cur_ext0 = state.ext0;
                for &v in &fm.active {
                    let s = sides[v];
                    let wv = g.node_weight[v];
                    let slack = if s == 0 { slack0 } else { slack1 };
                    if wv > slack {
                        continue;
                    }
                    let ncut = cur_cut + fm.deg_same[v] - fm.deg_other[v];
                    let ev = g.ext_weight[v];
                    let next0 = if s == 0 { cur_ext0 - ev } else { cur_ext0 + ev };
                    let nobj = partition_objective(ncut, next0, total_ext - next0, ext_mode);
                    if (nobj, ncut, v) < (pick_obj, pick_cut, pick) {
                        pick = v;
                        pick_obj = nobj;
                        pick_cut = ncut;
                    }
                }
                // On small graphs, allow an interior local search move if no active
                // vertex can move within balance bounds.
                if pick == usize::MAX && n <= 64 {
                    for (v, &s) in sides.iter().enumerate().take(n) {
                        if fm.locked[v] || fm.active_pos[v] != usize::MAX {
                            continue;
                        }
                        let wv = g.node_weight[v];
                        let slack = if s == 0 { slack0 } else { slack1 };
                        if wv > slack {
                            continue;
                        }
                        let ncut = cur_cut + fm.deg_same[v] - fm.deg_other[v];
                        let nobj = partition_objective(ncut, cur_ext0, state.ext1, ext_mode);
                        if (nobj, ncut) < (pick_obj, pick_cut) {
                            pick = v;
                            pick_obj = nobj;
                            pick_cut = ncut;
                        }
                    }
                }
            } else {
                let cur_imb = min_w
                    .saturating_sub(state.w0)
                    .max(state.w0.saturating_sub(max_w));
                let cur_cut = state.cut;
                let cur_ext0 = state.ext0;
                for (v, &s) in sides.iter().enumerate().take(n) {
                    if fm.locked[v] {
                        continue;
                    }
                    let wv = g.node_weight[v];
                    let nw0 = if s == 0 { state.w0 - wv } else { state.w0 + wv };
                    if nw0 == 0 || nw0 == total_w {
                        continue;
                    }
                    let nimb = min_w.saturating_sub(nw0).max(nw0.saturating_sub(max_w));
                    if nimb >= cur_imb {
                        continue;
                    }
                    let ncut = cur_cut + fm.deg_same[v] - fm.deg_other[v];
                    let ev = g.ext_weight[v];
                    let next0 = if s == 0 { cur_ext0 - ev } else { cur_ext0 + ev };
                    let nobj = partition_objective(ncut, next0, total_ext - next0, ext_mode);
                    if (nobj, ncut) < (pick_obj, pick_cut) {
                        pick = v;
                        pick_obj = nobj;
                        pick_cut = ncut;
                    }
                }
            }

            if pick == usize::MAX {
                break;
            }
            state.flip_and_lock(g, sides, fm, pick);
            fm.moves.push(pick);

            let now_balanced = state.w0 >= min_w && state.w0 <= max_w;
            let cur_obj = partition_objective(state.cut, state.ext0, state.ext1, ext_mode);
            let improved = if now_balanced != best_balanced {
                now_balanced
            } else {
                (cur_obj, state.cut) < (best_obj, best_cut)
            };
            if improved {
                best_balanced = now_balanced;
                best_obj = cur_obj;
                best_cut = state.cut;
                best_step = fm.moves.len();
                no_improve = 0;
            } else {
                no_improve += 1;
                if no_improve >= FM_NO_IMPROVE_LIMIT && now_balanced {
                    break;
                }
            }
        }

        final_balanced = best_balanced;
        final_obj = best_obj;
        final_cut = best_cut;

        if best_step == 0 || pass + 1 == MAX_FM_PASSES {
            for &u in &fm.moves[best_step..] {
                sides[u] ^= 1;
            }
            break;
        }
        for idx in (best_step..fm.moves.len()).rev() {
            let u = fm.moves[idx];
            state.flip_rollback(g, sides, fm, u);
        }
    }

    (final_balanced, final_obj, final_cut)
}
