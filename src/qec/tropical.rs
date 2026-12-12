//! Tropical `(min, +)` semiring effective distance, multiplicity, and leading
//! logical error asymptote analysis for [`DetectorErrorModel`].

use std::collections::{HashSet, VecDeque};

use super::dem::symptom_label;
use super::{DetectorErrorModel, MatchingDecoder};
use crate::error::{PrismError, ResourceKind, ResourceLimit, Result};
use crate::sim::compiled::PackedShots;

/// Default safety cap on logical chains enumerated by
/// [`DetectorErrorModel::leading_logical_error_asymptote`].
const MAX_ASYMPTOTE_CHAINS: usize = 50_000;

/// Minimum-weight undetectable logical fault distance and multiplicity of a
/// [`DetectorErrorModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EffectiveDistance {
    /// Minimum number of error mechanisms whose combined syndrome is zero and whose
    /// combined logical observable flip is nonzero.
    pub distance: usize,
    /// Number of distinct minimum-weight undetectable logical fault subsets.
    pub multiplicity: u64,
    /// Whether the model admitted the graphlike shortest-path fast path.
    pub graphlike: bool,
}

/// Leading low-`p` logical error asymptote `p_L(p) = coefficient * p^failing_weight`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LeadingAsymptote {
    pub distance: usize,
    pub failing_weight: usize,
    /// Leading coefficient `c_t` in `p_L(p) ~ c_t * p^t`, normalized against the
    /// physical error rate passed to [`DetectorErrorModel::leading_logical_error_asymptote`].
    pub coefficient: f64,
    pub chains_evaluated: usize,
    pub failing_subsets: usize,
}

impl LeadingAsymptote {
    /// Evaluate `coefficient * p^failing_weight`.
    pub fn evaluate(&self, p: f64) -> f64 {
        self.coefficient * p.powi(self.failing_weight as i32)
    }
}

struct CompiledDem<'a> {
    num_detectors: usize,
    num_observables: usize,
    dets: Vec<&'a [usize]>,
    obs: Vec<u64>,
    probs: Vec<f64>,
    det_to_mechs: Vec<Vec<usize>>,
    graphlike: bool,
}

type AdjEdge = (usize, usize, u64);

struct DemGraph {
    adj: Vec<Vec<AdjEdge>>,
    edges: Vec<Option<AdjEdge>>,
}

impl<'a> CompiledDem<'a> {
    fn from_model(model: &'a DetectorErrorModel) -> Result<Self> {
        let num_detectors = model.num_detectors();
        let num_observables = model.num_observables();
        if num_observables > 64 {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "tropical distance analysis supports at most 64 observables, got {num_observables}"
                ),
            });
        }
        let mut dets = Vec::new();
        let mut obs = Vec::new();
        let mut probs = Vec::new();
        let mut det_to_mechs = vec![Vec::new(); num_detectors];
        let mut graphlike = true;

        for mech in model.mechanisms() {
            let p = mech.probability();
            if !p.is_finite() || !(0.0..1.0).contains(&p) {
                return Err(PrismError::InvalidParameter {
                    message: format!(
                        "mechanism `{}` has probability {p}, outside [0, 1)",
                        symptom_label(mech)
                    ),
                });
            }
            if p == 0.0 {
                continue;
            }
            let dslice = mech.detectors();
            if dslice.len() > 2 {
                graphlike = false;
            }
            let idx = dets.len();
            for &d in dslice {
                det_to_mechs[d].push(idx);
            }
            let omask = mech
                .observables()
                .iter()
                .fold(0u64, |acc, &o| acc | (1u64 << o));
            dets.push(dslice);
            obs.push(omask);
            probs.push(p);
        }

        Ok(Self {
            num_detectors,
            num_observables,
            dets,
            obs,
            probs,
            det_to_mechs,
            graphlike,
        })
    }

    fn build_graph(&self) -> DemGraph {
        let bdry = self.num_detectors;
        let nv = bdry + 1;
        let mut adj = vec![Vec::new(); nv];
        let mut edges = vec![None; self.dets.len()];
        for (i, dslice) in self.dets.iter().enumerate() {
            let (u, v) = match dslice.len() {
                0 => continue,
                1 => (dslice[0], bdry),
                2 => (dslice[0], dslice[1]),
                _ => unreachable!("graphlike check guarantees at most 2 detectors"),
            };
            let o = self.obs[i];
            edges[i] = Some((u, v, o));
            adj[u].push((v, i, o));
            adj[v].push((u, i, o));
        }
        DemGraph { adj, edges }
    }
}

/// Doubled parity `(vertex, parity)` tropical `(min, +)` shortest-path search over a
/// single observable graphlike DEM. Anchoring on the lowest index observable-flipping
/// edge counts every minimum-weight logical cycle or boundary path once.
fn tropical_graphlike_distance(dem: &CompiledDem<'_>) -> Option<EffectiveDistance> {
    let w1 = dem
        .dets
        .iter()
        .zip(&dem.obs)
        .filter(|(d, o)| d.is_empty() && **o != 0)
        .count() as u64;
    if w1 > 0 {
        return Some(EffectiveDistance {
            distance: 1,
            multiplicity: w1,
            graphlike: true,
        });
    }

    let DemGraph { adj, edges } = dem.build_graph();
    let nv = dem.num_detectors + 1;
    let mut best_d = usize::MAX;
    let mut best_cnt = 0u64;
    let mut dist = vec![usize::MAX; 2 * nv];
    let mut cnt = vec![0u64; 2 * nv];
    let mut queue = VecDeque::new();

    for (e0, edge) in edges.iter().enumerate() {
        let Some((u, v, o0)) = *edge else { continue };
        if o0 == 0 {
            continue;
        }
        dist.fill(usize::MAX);
        cnt.fill(0);
        queue.clear();

        let start = u * 2;
        let target = v * 2;
        dist[start] = 1;
        cnt[start] = 1;
        queue.push_back(start);

        while let Some(st) = queue.pop_front() {
            let d_cur = dist[st];
            if d_cur >= best_d {
                continue;
            }
            let vert = st / 2;
            let par = st & 1;
            let c_cur = cnt[st];
            for &(nbr, e_idx, eo) in &adj[vert] {
                if e_idx == e0 || (eo != 0 && e_idx < e0) {
                    continue;
                }
                let nst = nbr * 2 + (par ^ usize::from(eo != 0));
                let nd = d_cur + 1;
                if nd < dist[nst] {
                    dist[nst] = nd;
                    cnt[nst] = c_cur;
                    if nd < best_d {
                        queue.push_back(nst);
                    }
                } else if nd == dist[nst] {
                    cnt[nst] = cnt[nst].saturating_add(c_cur);
                }
            }
        }

        if dist[target] < best_d {
            best_d = dist[target];
            best_cnt = cnt[target];
        } else if dist[target] == best_d && best_d < usize::MAX {
            best_cnt = best_cnt.saturating_add(cnt[target]);
        }
    }

    (best_d < usize::MAX).then_some(EffectiveDistance {
        distance: best_d,
        multiplicity: best_cnt,
        graphlike: true,
    })
}

/// Exact disjoint prefix blocking tropical IDA* over arbitrary hypergraph DEMs.
/// Uses a greedy maximal independent set lower bound on the detector incidence graph
/// and canonical lowest degree detector branching.
fn tropical_hypergraph_distance(
    dem: &CompiledDem<'_>,
    max_distance: usize,
) -> Option<EffectiveDistance> {
    let w1 = dem
        .dets
        .iter()
        .zip(&dem.obs)
        .filter(|(d, o)| d.is_empty() && **o != 0)
        .count() as u64;
    if w1 > 0 {
        return Some(EffectiveDistance {
            distance: 1,
            multiplicity: w1,
            graphlike: dem.graphlike,
        });
    }

    let num_dets = dem.num_detectors;
    let mut det_nbrs = vec![Vec::new(); num_dets];
    for dslice in &dem.dets {
        for &a in *dslice {
            for &b in *dslice {
                if a != b {
                    det_nbrs[a].push(b);
                }
            }
        }
    }
    for nbrs in &mut det_nbrs {
        nbrs.sort_unstable();
        nbrs.dedup();
    }

    let obs_mechs: Vec<usize> = dem
        .obs
        .iter()
        .enumerate()
        .filter_map(|(i, &o)| (o != 0).then_some(i))
        .collect();
    if obs_mechs.is_empty() {
        return None;
    }

    struct Search<'a> {
        dem: &'a CompiledDem<'a>,
        det_nbrs: &'a [Vec<usize>],
        syn: Vec<bool>,
        lit_count: usize,
        banned: Vec<u16>,
        covered_mark: Vec<u32>,
        mark_epoch: u32,
        solutions: u64,
    }

    impl Search<'_> {
        #[inline]
        fn toggle(&mut self, mi: usize) {
            for &d in self.dem.dets[mi] {
                if self.syn[d] {
                    self.syn[d] = false;
                    self.lit_count -= 1;
                } else {
                    self.syn[d] = true;
                    self.lit_count += 1;
                }
            }
        }

        fn lower_bound(&mut self, lit: &[usize]) -> usize {
            self.mark_epoch = self.mark_epoch.wrapping_add(1);
            if self.mark_epoch == 0 {
                self.covered_mark.fill(0);
                self.mark_epoch = 1;
            }
            let epoch = self.mark_epoch;
            let mut lb = 0usize;
            for &d in lit {
                if self.covered_mark[d] == epoch {
                    continue;
                }
                lb += 1;
                self.covered_mark[d] = epoch;
                for &nb in &self.det_nbrs[d] {
                    self.covered_mark[nb] = epoch;
                }
            }
            lb
        }

        fn dfs(&mut self, rem_budget: usize, cur_obs: u64) {
            if self.lit_count == 0 {
                if cur_obs != 0 {
                    self.solutions = self.solutions.saturating_add(1);
                }
                return;
            }
            if rem_budget == 0 {
                return;
            }

            let lit: Vec<usize> = self
                .syn
                .iter()
                .enumerate()
                .filter_map(|(d, &b)| b.then_some(d))
                .collect();
            if self.lower_bound(&lit) > rem_budget {
                return;
            }

            let mut best_det = lit[0];
            let mut best_deg = usize::MAX;
            for &d in &lit {
                let deg = self.dem.det_to_mechs[d]
                    .iter()
                    .filter(|&&mi| self.banned[mi] == 0)
                    .count();
                if deg == 0 {
                    return;
                }
                if deg < best_deg {
                    best_deg = deg;
                    best_det = d;
                    if best_deg == 1 {
                        break;
                    }
                }
            }

            let cands: Vec<usize> = self.dem.det_to_mechs[best_det]
                .iter()
                .copied()
                .filter(|&mi| self.banned[mi] == 0)
                .collect();

            for &mi in &cands {
                self.banned[mi] += 1;
                self.toggle(mi);
                self.dfs(rem_budget - 1, cur_obs ^ self.dem.obs[mi]);
                self.toggle(mi);
            }
            for &mi in &cands {
                self.banned[mi] -= 1;
            }
        }
    }

    let cap = max_distance.min(dem.dets.len());
    for budget in 2..=cap {
        let mut st = Search {
            dem,
            det_nbrs: &det_nbrs,
            syn: vec![false; num_dets],
            lit_count: 0,
            banned: vec![0u16; dem.dets.len()],
            covered_mark: vec![0u32; num_dets],
            mark_epoch: 0,
            solutions: 0,
        };
        for &e0 in &obs_mechs {
            st.banned[e0] += 1;
            st.toggle(e0);
            st.dfs(budget - 1, dem.obs[e0]);
            st.toggle(e0);
        }
        if st.solutions > 0 {
            return Some(EffectiveDistance {
                distance: budget,
                multiplicity: st.solutions,
                graphlike: dem.graphlike,
            });
        }
    }
    None
}

fn chain_limit_error(max_chains: usize) -> PrismError {
    PrismError::ResourceLimit(Box::new(ResourceLimit {
        backend: "tropical".to_string(),
        operation: "leading logical chain enumeration; use \
                    MatchingDecoder::estimate_logical_error_rate_splitting for larger distances"
            .to_string(),
        resource: ResourceKind::Entries,
        required: max_chains as u128 + 1,
        limit: max_chains as u128,
        env_var: None,
        knob: None,
        limit_source: crate::LimitSource::Detected,
    }))
}

fn enumerate_short_logical_chains(
    dem: &CompiledDem<'_>,
    max_len: usize,
    max_chains: usize,
) -> Result<Vec<Vec<usize>>> {
    let DemGraph { adj, edges } = dem.build_graph();
    let nv = dem.num_detectors + 1;
    let mut chains = Vec::new();
    if max_len >= 1 {
        for (i, (dslice, &o)) in dem.dets.iter().zip(&dem.obs).enumerate() {
            if dslice.is_empty() && o != 0 {
                if chains.len() >= max_chains {
                    return Err(chain_limit_error(max_chains));
                }
                chains.push(vec![i]);
            }
        }
    }
    let mut dist_to_v = vec![usize::MAX; nv];
    let mut visited_v = vec![false; nv];
    let mut path = Vec::with_capacity(max_len);

    struct ChainDfs<'a> {
        adj: &'a [Vec<AdjEdge>],
        dist_to_v: &'a [usize],
        e0: usize,
        target: usize,
        max_len: usize,
        max_chains: usize,
    }

    impl ChainDfs<'_> {
        fn run(
            &self,
            cur: usize,
            par: u8,
            visited: &mut [bool],
            path: &mut Vec<usize>,
            out: &mut Vec<Vec<usize>>,
        ) -> bool {
            if out.len() > self.max_chains {
                return false;
            }
            let used = path.len();
            if cur == self.target && used >= 2 {
                if par == 0 {
                    let mut sorted = path.clone();
                    sorted.sort_unstable();
                    out.push(sorted);
                }
                return out.len() <= self.max_chains;
            }
            if used >= self.max_len {
                return true;
            }
            let rem = self.max_len - used;
            for &(nbr, ei, eo) in &self.adj[cur] {
                if ei == self.e0 || (eo != 0 && ei < self.e0) {
                    continue;
                }
                if self.dist_to_v[nbr] > rem - 1 || (nbr != self.target && visited[nbr]) {
                    continue;
                }
                visited[nbr] = true;
                path.push(ei);
                let ok = self.run(nbr, par ^ u8::from(eo != 0), visited, path, out);
                path.pop();
                if nbr != self.target {
                    visited[nbr] = false;
                }
                if !ok {
                    return false;
                }
            }
            true
        }
    }

    for (e0, edge) in edges.iter().enumerate() {
        let Some((u, v, o0)) = *edge else { continue };
        if o0 == 0 {
            continue;
        }
        dist_to_v.fill(usize::MAX);
        let mut q = VecDeque::new();
        dist_to_v[v] = 0;
        q.push_back(v);
        while let Some(cur) = q.pop_front() {
            let dc = dist_to_v[cur];
            if dc + 1 >= max_len {
                continue;
            }
            for &(nbr, ei, eo) in &adj[cur] {
                if ei == e0 || (eo != 0 && ei < e0) {
                    continue;
                }
                if dist_to_v[nbr] == usize::MAX {
                    dist_to_v[nbr] = dc + 1;
                    q.push_back(nbr);
                }
            }
        }
        if dist_to_v[u] == usize::MAX || 1 + dist_to_v[u] > max_len {
            continue;
        }
        visited_v.fill(false);
        visited_v[u] = true;
        path.clear();
        path.push(e0);
        let ctx = ChainDfs {
            adj: &adj,
            dist_to_v: &dist_to_v,
            e0,
            target: v,
            max_len,
            max_chains,
        };
        if !ctx.run(u, 0, &mut visited_v, &mut path, &mut chains) {
            return Err(chain_limit_error(max_chains));
        }
    }
    Ok(chains)
}

fn collect_k_subsets(
    items: &[usize],
    start: usize,
    rem: usize,
    cur: &mut Vec<usize>,
    out: &mut HashSet<Vec<usize>>,
) {
    if rem == 0 {
        out.insert(cur.clone());
        return;
    }
    if items.len() - start < rem {
        return;
    }
    for i in start..=(items.len() - rem) {
        cur.push(items[i]);
        collect_k_subsets(items, i + 1, rem - 1, cur, out);
        cur.pop();
    }
}

impl DetectorErrorModel {
    /// Compute the exact minimum undetectable logical fault weight and its multiplicity.
    ///
    /// Graphlike models with one observable use a tropical `(min, +)` shortest-path search.
    /// Hypergraph or multi observable models use exact prefix blocking iterative deepening.
    ///
    /// # Errors
    ///
    /// Rejects models with more than 64 observables, invalid mechanism probabilities, or
    /// no undetectable logical fault.
    pub fn effective_distance(&self) -> Result<EffectiveDistance> {
        let dem = CompiledDem::from_model(self)?;
        let found = if dem.graphlike && dem.num_observables == 1 {
            tropical_graphlike_distance(&dem)
        } else {
            tropical_hypergraph_distance(&dem, dem.dets.len())
        };
        found.ok_or_else(|| PrismError::InvalidParameter {
            message: "detector error model contains no undetectable logical fault".into(),
        })
    }

    /// Compute the exact leading low-`p` logical error asymptote `c_t * p^t` for a
    /// graphlike model with one observable decoded by `decoder`, with `t = ceil(d_eff / 2)`.
    ///
    /// Scales mechanism probabilities linearly against `p_phys` and enumerates all logical
    /// chains of length at most `d_eff + 1` (up to 50,000 chains). For larger distances
    /// (`d >= 7`), prefer [`MatchingDecoder::estimate_logical_error_rate_splitting`].
    ///
    /// # Errors
    ///
    /// Rejects `p_phys` outside `(0, 1)`, hypergraph or multi observable models, decoder
    /// shape mismatches, or models exceeding the logical chain enumeration budget.
    pub fn leading_logical_error_asymptote(
        &self,
        p_phys: f64,
        decoder: &MatchingDecoder,
    ) -> Result<LeadingAsymptote> {
        if !p_phys.is_finite() || p_phys <= 0.0 || p_phys >= 1.0 {
            return Err(PrismError::InvalidParameter {
                message: format!("physical error rate p_phys must lie in (0, 1), got {p_phys}"),
            });
        }
        let dem = CompiledDem::from_model(self)?;
        if !dem.graphlike {
            return Err(PrismError::InvalidParameter {
                message: "leading_logical_error_asymptote requires a graphlike detector error \
                          model; call decompose_graphlike() first"
                    .into(),
            });
        }
        if dem.num_observables != 1 {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "leading_logical_error_asymptote requires exactly 1 logical observable, got {}",
                    dem.num_observables
                ),
            });
        }
        if decoder.num_detectors() != dem.num_detectors
            || decoder.num_observables() != dem.num_observables
        {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "decoder shape ({} detectors, {} observables) does not match model ({}, {})",
                    decoder.num_detectors(),
                    decoder.num_observables(),
                    dem.num_detectors,
                    dem.num_observables
                ),
            });
        }

        let eff =
            tropical_graphlike_distance(&dem).ok_or_else(|| PrismError::InvalidParameter {
                message: "detector error model contains no undetectable logical fault".into(),
            })?;
        let t_fail = eff.distance.div_ceil(2);
        let chains = enumerate_short_logical_chains(&dem, eff.distance + 1, MAX_ASYMPTOTE_CHAINS)?;

        let mut cand_set = HashSet::new();
        let mut buf = Vec::with_capacity(t_fail);
        for ch in &chains {
            if ch.len() >= t_fail {
                buf.clear();
                collect_k_subsets(ch, 0, t_fail, &mut buf, &mut cand_set);
            }
        }
        let cands: Vec<Vec<usize>> = cand_set.into_iter().collect();

        let m_words = dem.num_detectors.div_ceil(64);
        let inv_p = 1.0 / p_phys;
        let mut coeff = 0.0f64;
        let mut failing_subsets = 0usize;

        for chunk in cands.chunks(16_384) {
            let n_shots = chunk.len();
            let mut data = vec![0u64; n_shots * m_words];
            let mut true_obs = vec![false; n_shots];
            for (si, sub) in chunk.iter().enumerate() {
                let row = &mut data[si * m_words..(si + 1) * m_words];
                let mut o = 0u64;
                for &mi in sub {
                    for &d in dem.dets[mi] {
                        row[d / 64] ^= 1u64 << (d % 64);
                    }
                    o ^= dem.obs[mi];
                }
                true_obs[si] = (o & 1) != 0;
            }
            let shots = PackedShots::from_shot_major(data, n_shots, dem.num_detectors);
            let pred = decoder.decode_packed(&shots)?;
            let pred_words = pred.raw_data();
            for (si, sub) in chunk.iter().enumerate() {
                if ((pred_words[si] & 1) != 0) != true_obs[si] {
                    failing_subsets += 1;
                    let term: f64 = sub.iter().map(|&mi| dem.probs[mi] * inv_p).product();
                    coeff += term;
                }
            }
        }

        Ok(LeadingAsymptote {
            distance: eff.distance,
            failing_weight: t_fail,
            coefficient: coeff,
            chains_evaluated: chains.len(),
            failing_subsets,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qec::{QecBasis, QecCircuitNoise, QecProgram, SplittingOptions};

    fn brute_force_distance(model: &DetectorErrorModel, max_w: usize) -> (usize, u64) {
        let dem = CompiledDem::from_model(model).unwrap();
        let mut syn = vec![false; dem.num_detectors];
        for w in 1..=max_w {
            let mut cnt = 0u64;
            fn rec(
                dem: &CompiledDem<'_>,
                start: usize,
                rem: usize,
                syn: &mut [bool],
                lit: usize,
                obs: u64,
                cnt: &mut u64,
            ) {
                if rem == 0 {
                    if lit == 0 && obs != 0 {
                        *cnt += 1;
                    }
                    return;
                }
                for i in start..=(dem.dets.len() - rem) {
                    let mut nlit = lit;
                    for &d in dem.dets[i] {
                        if syn[d] {
                            syn[d] = false;
                            nlit -= 1;
                        } else {
                            syn[d] = true;
                            nlit += 1;
                        }
                    }
                    rec(dem, i + 1, rem - 1, syn, nlit, obs ^ dem.obs[i], cnt);
                    for &d in dem.dets[i] {
                        syn[d] = !syn[d];
                    }
                }
            }
            rec(&dem, 0, w, &mut syn, 0, 0, &mut cnt);
            if cnt > 0 {
                return (w, cnt);
            }
        }
        (usize::MAX, 0)
    }

    #[test]
    fn surface_d3_graphlike_and_raw_match_brute_force() {
        let prog =
            QecProgram::surface_memory(3, 3, QecBasis::Z, &QecCircuitNoise::uniform(1e-3)).unwrap();
        let raw = prog.detector_error_model().unwrap();
        let gl = raw.decompose_graphlike().unwrap();

        let eff_gl = gl.effective_distance().unwrap();
        assert!(eff_gl.graphlike);
        assert_eq!(
            (eff_gl.distance, eff_gl.multiplicity),
            brute_force_distance(&gl, 3)
        );
        assert_eq!(eff_gl.distance, 3);

        // Verify hypergraph path produces identical result on the graphlike model.
        let compiled_gl = CompiledDem::from_model(&gl).unwrap();
        let hyp_gl = tropical_hypergraph_distance(&compiled_gl, 4).unwrap();
        assert_eq!(
            (hyp_gl.distance, hyp_gl.multiplicity),
            (eff_gl.distance, eff_gl.multiplicity)
        );

        let eff_raw = raw.effective_distance().unwrap();
        assert!(!eff_raw.graphlike);
        assert_eq!(eff_raw.distance, 3);
        assert_eq!(eff_raw.multiplicity, 128);
    }

    #[test]
    fn color_d3_catches_circuit_hook_distance_drop() {
        let prog =
            QecProgram::color_memory(3, 3, QecBasis::Z, &QecCircuitNoise::uniform(1e-3)).unwrap();
        let raw = prog.detector_error_model().unwrap();
        let eff = raw.effective_distance().unwrap();
        assert!(!eff.graphlike);
        assert_eq!(
            (eff.distance, eff.multiplicity),
            brute_force_distance(&raw, 3)
        );
        assert_eq!(eff.distance, 2);
    }

    #[test]
    fn surface_d5_graphlike_distance_and_hypergraph_parity() {
        let prog =
            QecProgram::surface_memory(5, 5, QecBasis::Z, &QecCircuitNoise::uniform(1e-3)).unwrap();
        let gl = prog
            .detector_error_model()
            .unwrap()
            .decompose_graphlike()
            .unwrap();
        let eff = gl.effective_distance().unwrap();
        assert_eq!(eff.distance, 5);
        assert_eq!(eff.multiplicity, 620);

        let compiled = CompiledDem::from_model(&gl).unwrap();
        let hyp = tropical_hypergraph_distance(&compiled, 5).unwrap();
        assert_eq!((hyp.distance, hyp.multiplicity), (5, 620));
    }

    #[test]
    fn leading_asymptote_matches_d3_exact_and_d5_splitting() {
        let p = 1e-4;
        let prog3 =
            QecProgram::surface_memory(3, 3, QecBasis::Z, &QecCircuitNoise::uniform(p)).unwrap();
        let gl3 = prog3
            .detector_error_model()
            .unwrap()
            .decompose_graphlike()
            .unwrap();
        let dec3 = MatchingDecoder::from_model(&gl3).unwrap();
        let asym3 = gl3.leading_logical_error_asymptote(p, &dec3).unwrap();
        assert_eq!(asym3.distance, 3);
        assert_eq!(asym3.failing_weight, 2);

        // Brute-force all pairs at d=3 to verify exact leading coefficient.
        let dem3 = CompiledDem::from_model(&gl3).unwrap();
        let m = dem3.dets.len();
        let mut pairs = Vec::new();
        for i in 0..m {
            for j in (i + 1)..m {
                pairs.push(vec![i, j]);
            }
        }
        let m_words = dem3.num_detectors.div_ceil(64).max(1);
        let mut data = vec![0u64; pairs.len() * m_words];
        let mut obs = vec![false; pairs.len()];
        for (si, pair) in pairs.iter().enumerate() {
            let row = &mut data[si * m_words..(si + 1) * m_words];
            let mut o = 0u64;
            for &mi in pair {
                for &d in dem3.dets[mi] {
                    row[d / 64] ^= 1u64 << (d % 64);
                }
                o ^= dem3.obs[mi];
            }
            obs[si] = (o & 1) != 0;
        }
        let pred = dec3
            .decode_packed(&PackedShots::from_shot_major(
                data,
                pairs.len(),
                dem3.num_detectors,
            ))
            .unwrap();
        let mut bf_coeff = 0.0;
        for (si, pair) in pairs.iter().enumerate() {
            if ((pred.raw_data()[si] & 1) != 0) != obs[si] {
                bf_coeff += (dem3.probs[pair[0]] / p) * (dem3.probs[pair[1]] / p);
            }
        }
        assert!(
            (asym3.coefficient - bf_coeff).abs() / bf_coeff < 1e-4,
            "d=3 asymptote {} vs brute force {}",
            asym3.coefficient,
            bf_coeff
        );

        // d=5 leading asymptote agrees with multilevel splitting at p = 1e-4.
        let prog5 =
            QecProgram::surface_memory(5, 5, QecBasis::Z, &QecCircuitNoise::uniform(p)).unwrap();
        let gl5 = prog5
            .detector_error_model()
            .unwrap()
            .decompose_graphlike()
            .unwrap();
        let dec5 = MatchingDecoder::from_model(&gl5).unwrap();
        let asym5 = gl5.leading_logical_error_asymptote(p, &dec5).unwrap();
        let split5 = dec5
            .estimate_logical_error_rate_splitting(&gl5, &SplittingOptions::default())
            .unwrap();
        let rel = (asym5.evaluate(p) - split5.logical_error_rate).abs() / split5.logical_error_rate;
        assert!(
            rel < 0.25,
            "d=5 asymptote {:.3e} vs splitting {:.3e}",
            asym5.evaluate(p),
            split5.logical_error_rate
        );
    }

    #[test]
    fn validation_and_chain_cap_reject_bad_inputs() {
        let empty = DetectorErrorModel::from_text("error(0.01) D0\n").unwrap();
        assert!(empty.effective_distance().is_err());

        let prog3 =
            QecProgram::color_memory(3, 3, QecBasis::Z, &QecCircuitNoise::uniform(1e-3)).unwrap();
        let raw3 = prog3.detector_error_model().unwrap();
        let surf = QecProgram::surface_memory(3, 3, QecBasis::Z, &QecCircuitNoise::uniform(1e-3))
            .unwrap()
            .detector_error_model()
            .unwrap()
            .decompose_graphlike()
            .unwrap();
        let dec = MatchingDecoder::from_model(&surf).unwrap();
        assert!(raw3.leading_logical_error_asymptote(1e-3, &dec).is_err());
        assert!(surf.leading_logical_error_asymptote(0.0, &dec).is_err());

        // d=7 circuit-level DEM exceeds MAX_ASYMPTOTE_CHAINS and returns ResourceLimit cleanly.
        let prog7 =
            QecProgram::surface_memory(7, 7, QecBasis::Z, &QecCircuitNoise::uniform(1e-4)).unwrap();
        let gl7 = prog7
            .detector_error_model()
            .unwrap()
            .decompose_graphlike()
            .unwrap();
        let dec7 = MatchingDecoder::from_model(&gl7).unwrap();
        assert!(matches!(
            gl7.leading_logical_error_asymptote(1e-4, &dec7),
            Err(PrismError::ResourceLimit(_))
        ));
    }

    #[test]
    fn leading_asymptote_counts_weight_one_zero_detector_faults() {
        let dem = DetectorErrorModel::from_text("error(1e-3) L0\n").unwrap();
        let dec = MatchingDecoder::from_model(&dem).unwrap();
        let asym = dem.leading_logical_error_asymptote(1e-3, &dec).unwrap();
        assert_eq!(asym.distance, 1);
        assert_eq!(asym.failing_weight, 1);
        assert_eq!(asym.failing_subsets, 1);
        assert_eq!(asym.chains_evaluated, 1);
        assert!((asym.coefficient - 1.0).abs() < 1e-12);

        // Also verify when detectors exist alongside a 0-detector logical fault.
        let mixed = DetectorErrorModel::from_text(
            "error(2e-3) L0\n\
             error(1e-3) D0\n\
             error(1e-3) D0 D1\n\
             error(1e-3) D1 L0\n",
        )
        .unwrap();
        let dec_mixed = MatchingDecoder::from_model(&mixed).unwrap();
        let asym_mixed = mixed
            .leading_logical_error_asymptote(1e-3, &dec_mixed)
            .unwrap();
        assert_eq!(asym_mixed.distance, 1);
        assert_eq!(asym_mixed.failing_weight, 1);
        assert_eq!(asym_mixed.failing_subsets, 1);
        assert!((asym_mixed.coefficient - 2.0).abs() < 1e-12);
    }
}
