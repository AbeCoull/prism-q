//! Cluster growth, by rounds or by edge events, and the per-shot state it runs on.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use super::{BOUNDARY, EDGE_NONE, GROWTH_EPS, Stuck, UnionFindDecoder, VERTEX_NONE, uf_find};

const NEVER: u64 = f64::INFINITY.to_bits();

/// Growth of one vertex, `base + rate * now`, with `rate` one while its cluster is
/// active and zero otherwise. An edge has grown by the sum over its endpoints.
#[derive(Clone, Copy)]
struct VertexGrowth {
    stamp: u64,
    base: f64,
    rate: f64,
}

/// Growth of one edge in the rounds method.
#[derive(Clone, Copy, Default)]
struct EdgeGrowth {
    stamp: u64,
    grown: f64,
    /// Ends in an active cluster, counted afresh each round.
    ends: u32,
}

/// Next event of one vertex. Both times are lower bounds: a neighbor that stops growing
/// delays them, and one that starts covers the shared edge with an event of its own.
#[derive(Clone, Copy)]
struct VertexEvent {
    /// Saturation time of every edge but `edge`.
    after: f64,
    /// Key of the valid queue entry, [`NEVER`] without one.
    due: u64,
    /// Edge saturating at `due`, [`EDGE_NONE`] when only a scan can tell.
    edge: u32,
}

impl VertexEvent {
    const NONE: Self = Self {
        after: f64::INFINITY,
        due: NEVER,
        edge: EDGE_NONE,
    };
}

/// Cluster state, valid at the root, apart from the member link every vertex carries.
#[derive(Clone, Copy)]
pub(super) struct Cluster {
    size: u32,
    /// Edge ends in the cluster not saturated yet.
    open: u32,
    /// Lowest defect the cluster has kept growing from. Of several clusters stuck at
    /// one time, the one with the lowest token is reported.
    token: u32,
    pub(super) boundary_edge: u32,
    list_tail: u32,
    list_next: u32,
    /// Last batch that met the cluster.
    batch: u32,
    pub(super) parity: bool,
    pub(super) boundary: bool,
}

impl Cluster {
    #[inline]
    fn grows(&self) -> bool {
        self.parity && !self.boundary
    }
}

/// Queue key of a time. Bit patterns of nonnegative floats order as the floats do.
#[inline]
fn event_key(time: f64) -> u64 {
    (time.max(0.0) + 0.0).to_bits()
}

impl UnionFindDecoder {
    /// Grow the clusters seeded by `s.defects` until each is even or on the boundary.
    ///
    /// All active clusters grow at unit speed, and every edge saturating at one time
    /// fuses in one batch.
    pub(super) fn grow_clusters(
        &self,
        edge_weight: &[f64],
        s: &mut DecodeScratch,
    ) -> std::result::Result<(), Stuck> {
        s.batch = 0;
        if self.by_rounds {
            self.grow_by_rounds(edge_weight, s)
        } else {
            self.grow_by_events(edge_weight, s)
        }
    }

    /// Sweep the edges of every active cluster once per batch. An edge grows once for
    /// each of its ends in an active cluster.
    fn grow_by_rounds(
        &self,
        edge_weight: &[f64],
        s: &mut DecodeScratch,
    ) -> std::result::Result<(), Stuck> {
        s.active.clear();
        s.active.extend_from_slice(&s.defects);
        loop {
            s.batch += 1;
            let mut kept = 0;
            for i in 0..s.active.len() {
                let root = s.find(s.active[i]);
                let cluster = &mut s.cluster[root as usize];
                if cluster.batch != s.batch {
                    cluster.batch = s.batch;
                    if cluster.grows() {
                        s.active[kept] = root;
                        kept += 1;
                    }
                }
            }
            s.active.truncate(kept);
            if s.active.is_empty() {
                return Ok(());
            }

            s.touched.clear();
            for &root in &s.active {
                let mut stuck = true;
                let mut v = root;
                while v != VERTEX_NONE {
                    let begin = self.adj_offsets[v as usize] as usize;
                    let end = self.adj_offsets[v as usize + 1] as usize;
                    for &edge in &self.adj_edge[begin..end] {
                        let e = edge as usize;
                        if s.saturated_stamp[e] == s.shot_stamp {
                            continue;
                        }
                        stuck = false;
                        let growth = &mut s.edge_growth[e];
                        if growth.stamp != s.shot_stamp {
                            *growth = EdgeGrowth {
                                stamp: s.shot_stamp,
                                grown: 0.0,
                                ends: 0,
                            };
                        }
                        if growth.ends == 0 {
                            s.touched.push(edge);
                        }
                        growth.ends += 1;
                    }
                    v = s.cluster[v as usize].list_next;
                }
                if stuck {
                    return Err(s.stuck(root));
                }
            }

            let mut delta = f64::INFINITY;
            for &edge in &s.touched {
                let growth = &s.edge_growth[edge as usize];
                let slack = edge_weight[edge as usize] - growth.grown;
                delta = delta.min(slack / f64::from(growth.ends));
            }
            for i in 0..s.touched.len() {
                let edge = s.touched[i];
                let growth = &mut s.edge_growth[edge as usize];
                growth.grown += f64::from(growth.ends) * delta;
                growth.ends = 0;
                if growth.grown + GROWTH_EPS >= edge_weight[edge as usize] {
                    s.saturated_stamp[edge as usize] = s.shot_stamp;
                    self.fuse(s, edge);
                }
            }
        }
    }

    /// Keep the next saturation of every vertex in a queue, so a batch costs what it
    /// changes. Each edge with a growing endpoint is covered by an event, no later than
    /// its saturation, at one endpoint or the other: activating a vertex scans its
    /// edges, and deactivating one only delays them.
    fn grow_by_events(
        &self,
        edge_weight: &[f64],
        s: &mut DecodeScratch,
    ) -> std::result::Result<(), Stuck> {
        s.queue.clear();
        s.live = s.defects.len();
        for &defect in &s.defects {
            let cluster = &mut s.cluster[defect as usize];
            if cluster.open == 0 {
                return Err(Stuck { detector: defect });
            }
            cluster.token = defect;
            s.growth[defect as usize].rate = 1.0;
        }
        let mut first = NEVER;
        for i in 0..s.defects.len() {
            let defect = s.defects[i];
            self.scan(edge_weight, s, defect, f64::NEG_INFINITY);
            first = first.min(s.event[defect as usize].due);
        }

        // Many shots end with their first batch, which needs no queue.
        let mut now = f64::from_bits(first);
        let last = event_key(now + GROWTH_EPS);
        s.ripe.clear();
        for i in 0..s.defects.len() {
            let defect = s.defects[i];
            if s.event[defect as usize].due <= last {
                s.ripe.push(defect);
            } else {
                s.queue_event(defect);
            }
        }
        loop {
            s.fused.clear();
            for i in 0..s.ripe.len() {
                let v = s.ripe[i];
                let VertexEvent { after, edge, .. } = s.event[v as usize];
                if edge == EDGE_NONE || after <= now + GROWTH_EPS {
                    self.scan(edge_weight, s, v, now);
                } else {
                    self.advance(edge_weight, s, v, now);
                }
            }
            self.fuse_batch(s)?;
            if s.live == 0 {
                return Ok(());
            }
            for i in 0..s.ripe.len() {
                s.queue_event(s.ripe[i]);
            }
            s.set_rates(now);
            for i in 0..s.woken.len() {
                let v = s.woken[i];
                self.scan(edge_weight, s, v, f64::NEG_INFINITY);
                s.queue_event(v);
            }
            now = self.pop_batch(edge_weight, s);
        }
    }

    /// Merge clusters along `s.fused` and update `s.live`, failing if a cluster still
    /// active has no edge left to grow.
    fn fuse_batch(&self, s: &mut DecodeScratch) -> std::result::Result<(), Stuck> {
        s.batch += 1;
        s.changed.clear();
        for i in 0..s.fused.len() {
            let edge = s.fused[i];
            self.fuse(s, edge);
        }

        let mut stuck = VERTEX_NONE;
        let mut stuck_token = VERTEX_NONE;
        for i in 0..s.changed.len() {
            let root = s.changed[i].0;
            if s.parent[root as usize] != root {
                continue;
            }
            let cluster = &mut s.cluster[root as usize];
            if !cluster.grows() {
                cluster.token = VERTEX_NONE;
                continue;
            }
            s.live += 1;
            if cluster.open == 0 && cluster.token < stuck_token {
                stuck = root;
                stuck_token = cluster.token;
            }
        }
        if stuck != VERTEX_NONE {
            return Err(s.stuck(stuck));
        }
        Ok(())
    }

    /// Move the edges of `v` saturated at `now` to `s.fused` and find its next event.
    fn scan(&self, edge_weight: &[f64], s: &mut DecodeScratch, v: u32, now: f64) {
        #[cfg(test)]
        {
            s.scans += 1;
        }
        let VertexGrowth { base, rate, .. } = s.growth[v as usize];
        let mut next = f64::INFINITY;
        let mut after = f64::INFINITY;
        let mut next_edge = EDGE_NONE;
        let begin = self.adj_offsets[v as usize] as usize;
        let end = self.adj_offsets[v as usize + 1] as usize;
        for (&edge, &other) in self.adj_edge[begin..end]
            .iter()
            .zip(&self.adj_other[begin..end])
        {
            let e = edge as usize;
            if s.saturated_stamp[e] == s.shot_stamp {
                continue;
            }
            let (other_base, other_rate) = s.growth_of(other);
            let slack = edge_weight[e] - base - other_base;
            let speed = rate + other_rate;
            if speed == 0.0 {
                continue;
            }
            if slack - speed * now <= GROWTH_EPS {
                s.saturated_stamp[e] = s.shot_stamp;
                s.fused.push(edge);
                continue;
            }
            let due = slack / speed;
            if due < next {
                after = next;
                next = due;
                next_edge = edge;
            } else {
                after = after.min(due);
            }
        }
        s.event[v as usize] = VertexEvent {
            after,
            due: event_key(next),
            edge: next_edge,
        };
    }

    /// [`Self::scan`] for an event known to concern its recorded edge alone.
    fn advance(&self, edge_weight: &[f64], s: &mut DecodeScratch, v: u32, now: f64) {
        let VertexEvent { after, edge, .. } = s.event[v as usize];
        let e = edge as usize;
        let mut due = f64::INFINITY;
        if s.saturated_stamp[e] != s.shot_stamp {
            let (u_base, u_rate) = s.growth_of(self.edge_u[e]);
            let (v_base, v_rate) = s.growth_of(self.edge_v[e]);
            let slack = edge_weight[e] - u_base - v_base;
            let speed = u_rate + v_rate;
            if speed != 0.0 {
                if slack - speed * now <= GROWTH_EPS {
                    s.saturated_stamp[e] = s.shot_stamp;
                    s.fused.push(edge);
                } else {
                    due = slack / speed;
                }
            }
        }
        s.event[v as usize] = VertexEvent {
            after,
            due: event_key(due.min(after)),
            edge: if due < after { edge } else { EDGE_NONE },
        };
    }

    /// Move the vertices of the earliest events to `ripe` and return the time of the first
    /// saturation. An event queued too early goes back in the queue: starting a batch at
    /// one would shift its tolerance window.
    fn pop_batch(&self, edge_weight: &[f64], s: &mut DecodeScratch) -> f64 {
        s.ripe.clear();
        let mut now = 0.0;
        let mut last = NEVER;
        while let Some(&Reverse((key, v))) = s.queue.peek() {
            if key > last {
                break;
            }
            s.queue.pop();
            let event = s.event[v as usize];
            if event.due != key {
                continue;
            }
            if s.ripe.is_empty() {
                if event.edge != EDGE_NONE {
                    self.advance(edge_weight, s, v, f64::NEG_INFINITY);
                }
                let VertexEvent { due, edge, .. } = s.event[v as usize];
                if due == key && edge == EDGE_NONE {
                    self.scan(edge_weight, s, v, f64::NEG_INFINITY);
                }
                if s.event[v as usize].due > key {
                    s.queue_event(v);
                    continue;
                }
                now = f64::from_bits(key);
                last = event_key(now + GROWTH_EPS);
            }
            s.event[v as usize].due = NEVER;
            s.ripe.push(v);
        }
        assert!(!s.ripe.is_empty(), "an active cluster has an event");
        now
    }

    /// Merge the clusters `edge` joins. Rates wait for [`DecodeScratch::set_rates`],
    /// since a cluster can turn even and odd again within one batch.
    fn fuse(&self, s: &mut DecodeScratch, edge: u32) {
        let u = self.edge_u[edge as usize];
        let v = self.edge_v[edge as usize];
        self.activate(s, u);
        let ru = s.find(u);
        self.close_end(s, ru);
        if v == BOUNDARY {
            let cluster = &mut s.cluster[ru as usize];
            cluster.boundary = true;
            cluster.boundary_edge = cluster.boundary_edge.min(edge);
            return;
        }
        self.activate(s, v);
        let rv = s.find(v);
        self.close_end(s, rv);
        if ru != rv {
            s.union(ru, rv);
        }
    }

    /// Close one edge end of the cluster at `root`, noting the cluster as changed. The
    /// rounds method finds both out on its next sweep.
    #[inline]
    fn close_end(&self, s: &mut DecodeScratch, root: u32) {
        if self.by_rounds {
            return;
        }
        let cluster = &mut s.cluster[root as usize];
        cluster.open -= 1;
        if cluster.batch != s.batch {
            cluster.batch = s.batch;
            s.changed.push((root, cluster.list_tail));
            s.live -= usize::from(cluster.grows());
        }
    }

    /// Make `v` a cluster of its own unless this shot has already reached it.
    pub(super) fn activate(&self, s: &mut DecodeScratch, v: u32) {
        let at = v as usize;
        if s.growth[at].stamp == s.shot_stamp {
            return;
        }
        s.growth[at] = VertexGrowth {
            stamp: s.shot_stamp,
            base: 0.0,
            rate: 0.0,
        };
        s.parent[at] = v;
        s.cluster[at] = Cluster {
            size: 1,
            open: self.adj_offsets[at + 1] - self.adj_offsets[at],
            token: VERTEX_NONE,
            boundary_edge: EDGE_NONE,
            list_tail: v,
            list_next: VERTEX_NONE,
            batch: 0,
            parity: false,
            boundary: false,
        };
    }
}

/// Reusable per-shot decode state. Vertex and edge slots are validated by
/// stamp comparison against the current shot, so nothing is cleared between
/// shots and untouched slots cost nothing.
pub(in crate::qec) struct DecodeScratch {
    pub(super) shot_stamp: u64,
    /// Scans so far, for the tests that bound them.
    #[cfg(test)]
    pub(super) scans: usize,
    parent: Vec<u32>,
    pub(super) cluster: Vec<Cluster>,
    growth: Vec<VertexGrowth>,
    /// Empty in the rounds method.
    event: Vec<VertexEvent>,
    /// Empty in the events method.
    edge_growth: Vec<EdgeGrowth>,
    pub(super) defect_stamp: Vec<u64>,
    pub(super) dfs_stamp: Vec<u64>,
    pub(super) peeled_stamp: Vec<u64>,
    pub(super) saturated_stamp: Vec<u64>,
    /// Batches so far in this shot.
    batch: u32,
    /// Number of active clusters, kept by the events method.
    live: usize,
    queue: BinaryHeap<Reverse<(u64, u32)>>,
    ripe: Vec<u32>,
    /// Roots of the active clusters, in the rounds method.
    active: Vec<u32>,
    touched: Vec<u32>,
    pub(super) defects: Vec<u32>,
    fused: Vec<u32>,
    /// Root and last member of each cluster the batch changed, as they were before it.
    changed: Vec<(u32, u32)>,
    woken: Vec<u32>,
    pub(super) stack: Vec<u32>,
    pub(super) order: Vec<(u32, u32, u32)>,
}

impl DecodeScratch {
    pub(super) fn new(decoder: &UnionFindDecoder) -> Self {
        let vertices = decoder.num_detectors;
        let edges = decoder.edge_u.len();
        let by_rounds = decoder.by_rounds;
        let empty = Cluster {
            size: 0,
            open: 0,
            token: VERTEX_NONE,
            boundary_edge: EDGE_NONE,
            list_tail: VERTEX_NONE,
            list_next: VERTEX_NONE,
            batch: 0,
            parity: false,
            boundary: false,
        };
        let unreached = VertexGrowth {
            stamp: 0,
            base: 0.0,
            rate: 0.0,
        };
        Self {
            shot_stamp: 0,
            #[cfg(test)]
            scans: 0,
            parent: vec![0; vertices],
            cluster: vec![empty; vertices],
            growth: vec![unreached; vertices],
            event: vec![VertexEvent::NONE; if by_rounds { 0 } else { vertices }],
            edge_growth: vec![EdgeGrowth::default(); if by_rounds { edges } else { 0 }],
            defect_stamp: vec![0; vertices],
            dfs_stamp: vec![0; vertices],
            peeled_stamp: vec![0; vertices],
            saturated_stamp: vec![0; edges],
            batch: 0,
            live: 0,
            queue: BinaryHeap::new(),
            ripe: Vec::new(),
            active: Vec::new(),
            touched: Vec::new(),
            defects: Vec::new(),
            fused: Vec::new(),
            changed: Vec::new(),
            woken: Vec::new(),
            stack: Vec::new(),
            order: Vec::new(),
        }
    }

    pub(super) fn find(&mut self, v: u32) -> u32 {
        uf_find(&mut self.parent, v as usize) as u32
    }

    /// `(base, rate)` of `v`, zero for the boundary and for vertices not reached.
    #[inline(always)]
    fn growth_of(&self, v: u32) -> (f64, f64) {
        if v == BOUNDARY {
            return (0.0, 0.0);
        }
        let growth = &self.growth[v as usize];
        if growth.stamp == self.shot_stamp {
            (growth.base, growth.rate)
        } else {
            (0.0, 0.0)
        }
    }

    /// Give the members of every changed cluster the rate of the cluster they ended up
    /// in, and collect in `woken` those that start growing.
    fn set_rates(&mut self, now: f64) {
        self.woken.clear();
        for i in 0..self.changed.len() {
            let (head, tail) = self.changed[i];
            let root = self.find(head);
            let grows = self.cluster[root as usize].grows();
            if (self.growth[head as usize].rate != 0.0) == grows {
                continue;
            }
            let (rate, shift) = if grows { (1.0, -now) } else { (0.0, now) };
            let mut v = head;
            loop {
                let growth = &mut self.growth[v as usize];
                growth.base += shift;
                growth.rate = rate;
                if grows {
                    self.woken.push(v);
                }
                if v == tail {
                    break;
                }
                v = self.cluster[v as usize].list_next;
            }
        }
    }

    fn queue_event(&mut self, v: u32) {
        let due = self.event[v as usize].due;
        if due != NEVER {
            self.queue.push(Reverse((due, v)));
        }
    }

    fn stuck(&self, root: u32) -> Stuck {
        Stuck {
            detector: self.lowest_member(root),
        }
    }

    pub(super) fn lowest_member(&self, root: u32) -> u32 {
        let mut lowest = root;
        let mut v = root;
        while v != VERTEX_NONE {
            lowest = lowest.min(v);
            v = self.cluster[v as usize].list_next;
        }
        lowest
    }

    fn union(&mut self, a: u32, b: u32) {
        let (size_a, size_b) = (self.cluster[a as usize].size, self.cluster[b as usize].size);
        let (big, small) = if size_a > size_b || (size_a == size_b && a < b) {
            (a, b)
        } else {
            (b, a)
        };
        self.parent[small as usize] = big;
        let [cluster, absorbed] = self
            .cluster
            .get_disjoint_mut([big as usize, small as usize])
            .expect("distinct roots");
        let tail = cluster.list_tail;
        cluster.size += absorbed.size;
        cluster.open += absorbed.open;
        cluster.token = cluster.token.min(absorbed.token);
        cluster.parity ^= absorbed.parity;
        cluster.boundary |= absorbed.boundary;
        cluster.boundary_edge = cluster.boundary_edge.min(absorbed.boundary_edge);
        cluster.list_tail = absorbed.list_tail;
        self.cluster[tail as usize].list_next = small;
    }
}
