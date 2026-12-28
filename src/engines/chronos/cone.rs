//! Causal cones of MaxCut QAOA observables, grown over the graph rather than the gate list.

use crate::graphs::Graph;

/// The part of a graph that depth `p` lets an observable depend on.
///
/// Vertices carry local indices in breadth-first order from the measured ones, which come
/// first. An edge joining two vertices at distance `p` commutes with every kept gate that
/// follows it, so it is absent.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct Cone {
    /// Measured vertices, the locals `0..roots`.
    pub(super) roots: u32,
    pub(super) depth: u32,
    /// Distance of each local vertex from the measured set, nondecreasing.
    pub(super) dist: Vec<u32>,
    /// Local endpoints, smaller first, and the class of the edge weight.
    pub(super) edges: Vec<(u32, u32, u32)>,
    /// Local endpoints and weight classes in compressed adjacency form.
    offsets: Vec<u32>,
    adjacent: Vec<(u32, u32)>,
}

impl Cone {
    pub(super) fn num_vertices(&self) -> usize {
        self.dist.len()
    }

    pub(super) fn adjacent(&self, v: usize) -> &[(u32, u32)] {
        &self.adjacent[self.offsets[v] as usize..self.offsets[v + 1] as usize]
    }

    /// Independent cycles, counting each connected part of the cone separately.
    pub(super) fn cycle_rank(&self) -> usize {
        let mut parent: Vec<u32> = (0..self.num_vertices() as u32).collect();
        let mut rank = 0;
        for &(u, v, _) in &self.edges {
            let (a, b) = (find(&mut parent, u), find(&mut parent, v));
            if a == b {
                rank += 1;
            } else {
                parent[a as usize] = b;
            }
        }
        rank
    }

    fn index_adjacency(&mut self) {
        let n = self.num_vertices();
        self.offsets.clear();
        self.offsets.resize(n + 1, 0);
        for &(u, v, _) in &self.edges {
            self.offsets[u as usize + 1] += 1;
            self.offsets[v as usize + 1] += 1;
        }
        for v in 0..n {
            self.offsets[v + 1] += self.offsets[v];
        }
        self.adjacent.clear();
        self.adjacent.resize(2 * self.edges.len(), (0, 0));
        // Fill each list from its end, which leaves the offsets where they belong.
        for &(u, v, w) in self.edges.iter().rev() {
            for (from, to) in [(u, v), (v, u)] {
                let from = from as usize;
                self.adjacent[self.offsets[from + 1] as usize - 1] = (to, w);
                self.offsets[from + 1] -= 1;
            }
        }
        for v in 0..n {
            self.offsets[v] = self.offsets[v + 1];
        }
        self.offsets[n] = self.adjacent.len() as u32;
    }
}

fn find(parent: &mut [u32], mut v: u32) -> u32 {
    while parent[v as usize] != v {
        parent[v as usize] = parent[parent[v as usize] as usize];
        v = parent[v as usize];
    }
    v
}

/// Edge weights replaced by indices into the distinct values.
#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct WeightClasses {
    pub(super) values: Vec<f64>,
    /// Class of each edge, empty when every edge is in class 0.
    of_edge: Vec<u32>,
}

impl WeightClasses {
    /// Number the distinct weights of `graph`, starting from the values already in `known`.
    pub(super) fn new(graph: &Graph, known: &[f64]) -> Self {
        let mut values = known.to_vec();
        let mut class_of = crate::hash::FxHashMap::default();
        for (class, value) in values.iter().enumerate() {
            class_of.insert(value.to_bits(), class as u32);
        }
        let mut class = |w: f64| {
            // Negative zero names the same coupling as zero.
            let w = w + 0.0;
            *class_of.entry(w.to_bits()).or_insert_with(|| {
                values.push(w);
                values.len() as u32 - 1
            })
        };
        let of_edge = match graph.weights() {
            Some(weights) => weights.iter().map(|&w| class(w)).collect(),
            None if class(1.0) == 0 => Vec::new(),
            None => vec![class(1.0); graph.num_edges()],
        };
        Self { values, of_edge }
    }

    /// Whether most values are left over from earlier graphs.
    pub(super) fn is_mostly_stale(&self) -> bool {
        let mut used = vec![false; self.values.len()];
        self.of_edge.iter().for_each(|&c| used[c as usize] = true);
        let used = used.iter().filter(|&&u| u).count().max(1);
        self.values.len() > 2 * used + 16
    }

    fn of(&self, edge: u32) -> u32 {
        self.of_edge.get(edge as usize).copied().unwrap_or(0)
    }
}

/// Buffers that let one thread grow cones without clearing per-graph state.
pub(super) struct ConeGrower<'g> {
    graph: &'g Graph,
    classes: &'g WeightClasses,
    depth: u32,
    /// Epoch and local index of each graph vertex.
    seen: Vec<(u32, u32)>,
    epoch: u32,
    globals: Vec<u32>,
    /// Edges of the last cone, a size to reserve for the next.
    edges: usize,
}

impl<'g> ConeGrower<'g> {
    pub(super) fn new(graph: &'g Graph, classes: &'g WeightClasses, depth: usize) -> Self {
        Self {
            graph,
            classes,
            depth: depth as u32,
            seen: vec![(0, 0); graph.num_vertices()],
            epoch: 0,
            globals: Vec::new(),
            edges: 0,
        }
    }

    /// Grow the cone of the Z parity on `roots`, or report the size it passed
    /// `max_vertices` at.
    pub(super) fn grow(
        &mut self,
        roots: impl IntoIterator<Item = u32>,
        max_vertices: usize,
    ) -> Result<Cone, usize> {
        self.epoch += 1;
        let mut cone = Cone {
            depth: self.depth,
            dist: Vec::with_capacity(self.globals.len()),
            edges: Vec::with_capacity(self.edges),
            ..Cone::default()
        };
        self.globals.clear();
        for v in roots {
            self.visit(v, 0, &mut cone);
        }
        cone.roots = self.globals.len() as u32;
        let mut next = 0;
        while next < self.globals.len() && cone.dist[next] < self.depth {
            let (v, d) = (self.globals[next] as usize, cone.dist[next]);
            let graph = self.graph;
            for (&w, &e) in graph.neighbors(v).iter().zip(graph.incident_edges(v)) {
                let class = self.classes.of(e);
                if self.classes.values[class as usize] == 0.0 {
                    continue;
                }
                let local = self.visit(w, d + 1, &mut cone);
                if local > next as u32 {
                    cone.edges.push((next as u32, local, class));
                }
            }
            if self.globals.len() > max_vertices {
                return Err(self.globals.len());
            }
            next += 1;
        }
        cone.index_adjacency();
        self.edges = cone.edges.len();
        Ok(cone)
    }

    fn visit(&mut self, v: u32, dist: u32, cone: &mut Cone) -> u32 {
        let slot = &mut self.seen[v as usize];
        if slot.0 != self.epoch {
            *slot = (self.epoch, self.globals.len() as u32);
            self.globals.push(v);
            cone.dist.push(dist);
        }
        slot.1
    }
}
