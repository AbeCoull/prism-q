//! Layer extraction, 1-WL color refinement, and automatic symmetry detection.

use std::collections::HashSet;
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, FRAC_PI_4, PI};

use num_complex::Complex64;

use crate::circuit::{Circuit, Instruction};
use crate::error::{PrismError, Result};
use crate::gates::Gate;
use crate::hash::FxHashMap;

#[derive(Clone, Debug)]
pub(super) enum LayerOp {
    Diagonal {
        rz: Vec<f64>,
        rzz: Vec<(usize, usize, f64)>,
        cphase: Vec<(usize, usize, f64)>,
    },
    SingleQubit {
        tags: Vec<(u8, u64)>,
        mats: Vec<[[Complex64; 2]; 2]>,
        uniform_rx: Option<f64>,
        uniform_h: bool,
    },
}

#[derive(Clone, Debug)]
pub(super) struct TwinBlockDecomposition {
    pub(super) blocks: Vec<Vec<usize>>,
    pub(super) block_of: Vec<usize>,
}

#[derive(Clone, Debug)]
pub(super) enum DetectedSymmetry {
    TwinBlocks(TwinBlockDecomposition),
    Ring {
        /// `order[pos]` is the circuit qubit at ring index `pos`.
        order: Vec<usize>,
        /// `pos_of[q]` is the ring index of circuit qubit `q`.
        pos_of: Vec<usize>,
        z2_flip: bool,
    },
    Torus {
        lx: usize,
        ly: usize,
        /// `order[r * lx + c]` is the circuit qubit at torus coordinate `(r, c)`.
        order: Vec<usize>,
        /// `pos_of[q]` is `r * lx + c` for circuit qubit `q`.
        pos_of: Vec<usize>,
        z2_flip: bool,
    },
}

fn gate_1q_matrix_and_tag(g: &Gate, inv_tol: f64) -> Option<(u8, u64, [[Complex64; 2]; 2])> {
    let c0 = Complex64::new(0.0, 0.0);
    let c1 = Complex64::new(1.0, 0.0);
    match *g {
        Gate::H => Some((
            1,
            0,
            [
                [
                    Complex64::new(FRAC_1_SQRT_2, 0.0),
                    Complex64::new(FRAC_1_SQRT_2, 0.0),
                ],
                [
                    Complex64::new(FRAC_1_SQRT_2, 0.0),
                    Complex64::new(-FRAC_1_SQRT_2, 0.0),
                ],
            ],
        )),
        Gate::X => Some((2, 0, [[c0, c1], [c1, c0]])),
        Gate::Y => Some((
            5,
            0,
            [
                [c0, Complex64::new(0.0, -1.0)],
                [Complex64::new(0.0, 1.0), c0],
            ],
        )),
        Gate::SX => {
            let p = Complex64::new(0.5, 0.5);
            let m = Complex64::new(0.5, -0.5);
            Some((6, 0, [[p, m], [m, p]]))
        }
        Gate::SXdg => {
            let p = Complex64::new(0.5, -0.5);
            let m = Complex64::new(0.5, 0.5);
            Some((7, 0, [[p, m], [m, p]]))
        }
        Gate::Rx(a) => {
            let qa = try_quantize(a, inv_tol)?;
            let c = (0.5 * a).cos();
            let s = -(0.5 * a).sin();
            Some((
                3,
                qa as u64,
                [
                    [Complex64::new(c, 0.0), Complex64::new(0.0, s)],
                    [Complex64::new(0.0, s), Complex64::new(c, 0.0)],
                ],
            ))
        }
        Gate::Ry(a) => {
            let qa = try_quantize(a, inv_tol)?;
            let c = (0.5 * a).cos();
            let s = (0.5 * a).sin();
            Some((
                4,
                qa as u64,
                [
                    [Complex64::new(c, 0.0), Complex64::new(-s, 0.0)],
                    [Complex64::new(s, 0.0), Complex64::new(c, 0.0)],
                ],
            ))
        }
        Gate::Id
        | Gate::Z
        | Gate::S
        | Gate::Sdg
        | Gate::T
        | Gate::Tdg
        | Gate::Rz(_)
        | Gate::P(_)
        | Gate::Rzz(_)
        | Gate::Cx
        | Gate::Cz
        | Gate::Swap
        | Gate::Cu(_)
        | Gate::Mcu(_)
        | Gate::Fused(_)
        | Gate::BatchPhase(_)
        | Gate::BatchRzz(_)
        | Gate::DiagonalBatch(_)
        | Gate::MultiFused(_)
        | Gate::Fused2q(_)
        | Gate::Multi2q(_)
        | Gate::QftBlock { .. }
        | Gate::PauliRot(_)
        | Gate::MultiPauliRot(_)
        | Gate::Unitary(_) => None,
    }
}

type WlNbrSig = Vec<(usize, u8, i64, usize)>;
type WlColorMap = FxHashMap<(usize, WlNbrSig), usize>;
type SparseEdge = (usize, usize, (i64, i64));
type IntraEdge = (usize, (i64, i64));

const MAX_QUANTIZABLE_SCALED: f64 = 1e15;

#[inline]
fn try_quantize(x: f64, inv_tol: f64) -> Option<i64> {
    let scaled = x * inv_tol;
    if !scaled.is_finite() || scaled.abs() > MAX_QUANTIZABLE_SCALED {
        return None;
    }
    Some(scaled.round() as i64)
}

#[inline]
fn quantize(x: f64, inv_tol: f64) -> i64 {
    (x * inv_tol).round() as i64
}

pub(super) fn extract_layers(circuit: &Circuit, tol: f64) -> Result<Vec<LayerOp>> {
    let n = circuit.num_qubits;
    let inv_tol = (1.0 / tol).min(1e12);
    let mut layers: Vec<LayerOp> = Vec::new();
    let insts = &circuit.instructions;
    let mut i = 0;

    while i < insts.len() {
        match &insts[i] {
            Instruction::Barrier { .. } => {
                i += 1;
                continue;
            }
            Instruction::Gate { gate: Gate::Id, .. } => {
                i += 1;
                continue;
            }
            Instruction::Gate { gate, targets } => {
                let is_diag = matches!(
                    gate,
                    Gate::Z
                        | Gate::S
                        | Gate::Sdg
                        | Gate::T
                        | Gate::Tdg
                        | Gate::Rz(_)
                        | Gate::P(_)
                        | Gate::Rzz(_)
                        | Gate::Cz
                ) || (targets.len() == 2 && gate.controlled_phase().is_some());
                if is_diag {
                    let start_i = i;
                    let mut rz = vec![0.0f64; n];
                    let mut rzz_map: FxHashMap<(usize, usize), f64> = FxHashMap::default();
                    let mut cp_map: FxHashMap<(usize, usize), f64> = FxHashMap::default();
                    while i < insts.len() {
                        match &insts[i] {
                            Instruction::Barrier { .. }
                            | Instruction::Gate { gate: Gate::Id, .. } => {
                                i += 1;
                                continue;
                            }
                            Instruction::Gate { gate, targets } => match *gate {
                                Gate::Z => rz[targets[0]] += PI,
                                Gate::S => rz[targets[0]] += FRAC_PI_2,
                                Gate::Sdg => rz[targets[0]] -= FRAC_PI_2,
                                Gate::T => rz[targets[0]] += FRAC_PI_4,
                                Gate::Tdg => rz[targets[0]] -= FRAC_PI_4,
                                Gate::Rz(a) | Gate::P(a) => {
                                    if !a.is_finite() {
                                        return Err(PrismError::IncompatibleBackend {
                                            backend: "OrbitQuotient".into(),
                                            reason: "non-finite rotation angle".into(),
                                        });
                                    }
                                    rz[targets[0]] += a;
                                }
                                Gate::Rzz(a) => {
                                    if !a.is_finite() {
                                        return Err(PrismError::IncompatibleBackend {
                                            backend: "OrbitQuotient".into(),
                                            reason: "non-finite rotation angle".into(),
                                        });
                                    }
                                    let key =
                                        (targets[0].min(targets[1]), targets[0].max(targets[1]));
                                    *rzz_map.entry(key).or_insert(0.0) += a;
                                }
                                Gate::Cz => {
                                    let key =
                                        (targets[0].min(targets[1]), targets[0].max(targets[1]));
                                    *cp_map.entry(key).or_insert(0.0) += PI;
                                }
                                Gate::Cu(_) | Gate::Mcu(_) => {
                                    if targets.len() == 2
                                        && let Some(p) = gate.controlled_phase()
                                    {
                                        let arg = p.arg();
                                        if !arg.is_finite() {
                                            return Err(PrismError::IncompatibleBackend {
                                                backend: "OrbitQuotient".into(),
                                                reason: "non-finite controlled phase".into(),
                                            });
                                        }
                                        let key = (
                                            targets[0].min(targets[1]),
                                            targets[0].max(targets[1]),
                                        );
                                        *cp_map.entry(key).or_insert(0.0) += arg;
                                    } else {
                                        break;
                                    }
                                }
                                Gate::Id
                                | Gate::X
                                | Gate::Y
                                | Gate::H
                                | Gate::SX
                                | Gate::SXdg
                                | Gate::Rx(_)
                                | Gate::Ry(_)
                                | Gate::Cx
                                | Gate::Swap
                                | Gate::Fused(_)
                                | Gate::BatchPhase(_)
                                | Gate::BatchRzz(_)
                                | Gate::DiagonalBatch(_)
                                | Gate::MultiFused(_)
                                | Gate::Fused2q(_)
                                | Gate::Multi2q(_)
                                | Gate::QftBlock { .. }
                                | Gate::PauliRot(_)
                                | Gate::MultiPauliRot(_)
                                | Gate::Unitary(_) => break,
                            },
                            _ => break,
                        }
                        i += 1;
                    }
                    if i == start_i {
                        return Err(PrismError::IncompatibleBackend {
                            backend: "OrbitQuotient".into(),
                            reason: format!("unsupported instruction at index {i}"),
                        });
                    }
                    let mut rzz: Vec<(usize, usize, f64)> = rzz_map
                        .into_iter()
                        .filter(|(_, a)| a.abs() > tol)
                        .map(|((u, v), a)| (u, v, a))
                        .collect();
                    rzz.sort_by_key(|&(u, v, _)| (u, v));
                    let mut cphase: Vec<(usize, usize, f64)> = cp_map
                        .into_iter()
                        .filter(|(_, a)| a.abs() > tol)
                        .map(|((u, v), a)| (u, v, a))
                        .collect();
                    cphase.sort_by_key(|&(u, v, _)| (u, v));
                    if rz.iter().any(|&a| try_quantize(a, inv_tol).is_none())
                        || rzz
                            .iter()
                            .any(|&(_, _, a)| try_quantize(a, inv_tol).is_none())
                        || cphase
                            .iter()
                            .any(|&(_, _, a)| try_quantize(a, inv_tol).is_none())
                    {
                        return Err(PrismError::IncompatibleBackend {
                            backend: "OrbitQuotient".into(),
                            reason: "rotation angle exceeds quantization range".into(),
                        });
                    }
                    layers.push(LayerOp::Diagonal { rz, rzz, cphase });
                } else {
                    let id = [
                        [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
                        [Complex64::new(0.0, 0.0), Complex64::new(1.0, 0.0)],
                    ];
                    let mut tags = vec![(0u8, 0u64); n];
                    let mut mats = vec![id; n];
                    let mut seen = vec![false; n];
                    let mut uniform_rx: Option<f64> = None;
                    let mut all_same_rx = true;
                    let mut all_h = true;
                    while i < insts.len() {
                        match &insts[i] {
                            Instruction::Barrier { .. }
                            | Instruction::Gate { gate: Gate::Id, .. } => {
                                i += 1;
                                continue;
                            }
                            Instruction::Gate { gate, targets } => {
                                let Some((tag, bits, mat)) = gate_1q_matrix_and_tag(gate, inv_tol)
                                else {
                                    break;
                                };
                                let q = targets[0];
                                if seen[q] {
                                    break;
                                }
                                seen[q] = true;
                                tags[q] = (tag, bits);
                                mats[q] = mat;
                                if let Gate::Rx(a) = *gate {
                                    if let Some(prev) = uniform_rx {
                                        if (prev - a).abs() > tol {
                                            all_same_rx = false;
                                        }
                                    } else {
                                        uniform_rx = Some(a);
                                    }
                                    all_h = false;
                                } else if matches!(gate, Gate::H) {
                                    all_same_rx = false;
                                } else {
                                    all_same_rx = false;
                                    all_h = false;
                                }
                            }
                            _ => break,
                        }
                        i += 1;
                    }
                    if !seen.iter().any(|&s| s) {
                        return Err(PrismError::IncompatibleBackend {
                            backend: "OrbitQuotient".into(),
                            reason: format!("unsupported instruction at index {i}"),
                        });
                    }
                    let all_seen = seen.iter().all(|&s| s);
                    layers.push(LayerOp::SingleQubit {
                        tags,
                        mats,
                        uniform_rx: if all_seen && all_same_rx {
                            uniform_rx
                        } else {
                            None
                        },
                        uniform_h: all_seen && all_h,
                    });
                }
            }
            _ => {
                return Err(PrismError::IncompatibleBackend {
                    backend: "OrbitQuotient".into(),
                    reason: "orbit quotienting supports unitary diagonal and single-qubit layers"
                        .into(),
                });
            }
        }
    }
    Ok(layers)
}

fn init_local_colors(n: usize, layers: &[LayerOp], inv_tol: f64) -> (Vec<usize>, usize) {
    let mut init_sig: Vec<Vec<(usize, u8, i64)>> = vec![Vec::new(); n];
    for (li, layer) in layers.iter().enumerate() {
        match layer {
            LayerOp::Diagonal { rz, .. } => {
                for (q, &a) in rz.iter().enumerate() {
                    let qa = quantize(a, inv_tol);
                    if qa != 0 {
                        init_sig[q].push((li, 10, qa));
                    }
                }
            }
            LayerOp::SingleQubit { tags, .. } => {
                for (q, &(t, b)) in tags.iter().enumerate() {
                    init_sig[q].push((li, t, b as i64));
                }
            }
        }
    }

    let mut color = vec![0usize; n];
    let mut map: FxHashMap<Vec<(usize, u8, i64)>, usize> = FxHashMap::default();
    for (q, sig) in init_sig.into_iter().enumerate() {
        let next = map.len();
        color[q] = *map.entry(sig).or_insert(next);
    }
    let num_classes = map.len();
    (color, num_classes)
}

fn wl1_refine(
    n: usize,
    layers: &[LayerOp],
    inv_tol: f64,
    mut color: Vec<usize>,
    mut num_classes: usize,
) -> (Vec<usize>, usize) {
    let mut adj: Vec<Vec<(usize, u8, i64, usize)>> = vec![Vec::new(); n];
    for (li, layer) in layers.iter().enumerate() {
        if let LayerOp::Diagonal { rzz, cphase, .. } = layer {
            for &(u, v, a) in rzz {
                let qa = quantize(a, inv_tol);
                adj[u].push((li, 1, qa, v));
                adj[v].push((li, 1, qa, u));
            }
            for &(u, v, a) in cphase {
                let qa = quantize(a, inv_tol);
                adj[u].push((li, 2, qa, v));
                adj[v].push((li, 2, qa, u));
            }
        }
    }

    for _ in 0..n {
        if num_classes == n {
            break;
        }
        let mut next_map: WlColorMap = FxHashMap::default();
        let mut next_color = vec![0usize; n];
        for q in 0..n {
            let mut nbr_sig: Vec<(usize, u8, i64, usize)> = adj[q]
                .iter()
                .map(|&(li, k, w, r)| (li, k, w, color[r]))
                .collect();
            nbr_sig.sort_unstable();
            let next = next_map.len();
            next_color[q] = *next_map.entry((color[q], nbr_sig)).or_insert(next);
        }
        let new_classes = next_map.len();
        color = next_color;
        if new_classes == num_classes {
            break;
        }
        num_classes = new_classes;
    }
    (color, num_classes)
}

fn external_adj_equal(
    adj_u: &[(usize, usize, (i64, i64))],
    adj_v: &[(usize, usize, (i64, i64))],
    u: usize,
    v: usize,
) -> bool {
    let mut i = 0;
    let mut j = 0;
    loop {
        while i < adj_u.len() && adj_u[i].1 == v {
            i += 1;
        }
        while j < adj_v.len() && adj_v[j].1 == u {
            j += 1;
        }
        match (adj_u.get(i), adj_v.get(j)) {
            (None, None) => return true,
            (Some(a), Some(b)) if a == b => {
                i += 1;
                j += 1;
            }
            _ => return false,
        }
    }
}

fn collect_edge_profile(
    adj_u: &[(usize, usize, (i64, i64))],
    target: usize,
) -> Vec<(usize, (i64, i64))> {
    adj_u
        .iter()
        .filter(|&&(_, w, _)| w == target)
        .map(|&(li, _, wt)| (li, wt))
        .collect()
}

fn detect_twin_blocks(
    n: usize,
    layers: &[LayerOp],
    wl_colors: &[usize],
    inv_tol: f64,
) -> Option<TwinBlockDecomposition> {
    let mut adj: Vec<Vec<SparseEdge>> = vec![Vec::new(); n];
    for (li, layer) in layers.iter().enumerate() {
        if let LayerOp::Diagonal { rzz, cphase, .. } = layer {
            let mut m: FxHashMap<(usize, usize), (i64, i64)> = FxHashMap::default();
            for &(u, v, a) in rzz {
                let key = (u.min(v), u.max(v));
                m.entry(key).or_insert((0, 0)).0 += quantize(a, inv_tol);
            }
            for &(u, v, a) in cphase {
                let key = (u.min(v), u.max(v));
                m.entry(key).or_insert((0, 0)).1 += quantize(a, inv_tol);
            }
            for ((u, v), wt) in m {
                if wt != (0, 0) {
                    adj[u].push((li, v, wt));
                    adj[v].push((li, u, wt));
                }
            }
        }
    }
    for list in &mut adj {
        list.sort_unstable();
    }

    // False twins share identical open neighborhood lists and WL colors.
    let mut false_map: FxHashMap<(usize, &[SparseEdge]), Vec<usize>> = FxHashMap::default();
    for q in 0..n {
        false_map
            .entry((wl_colors[q], adj[q].as_slice()))
            .or_default()
            .push(q);
    }

    let mut blocks: Vec<Vec<usize>> = Vec::new();
    let mut singletons: Vec<usize> = Vec::new();
    for mut cls in false_map.into_values() {
        cls.sort_unstable();
        if cls.len() >= 2 {
            blocks.push(cls);
        } else {
            singletons.push(cls[0]);
        }
    }
    singletons.sort_unstable();

    // True twins must be directly adjacent in at least one layer, so each singleton only
    // checks representatives already placed among its own neighbors.
    let mut is_singleton = vec![false; n];
    for &u in &singletons {
        is_singleton[u] = true;
    }
    let mut class_of = vec![usize::MAX; n];
    let mut true_classes: Vec<Vec<usize>> = Vec::new();
    let mut true_intra: Vec<Option<Vec<IntraEdge>>> = Vec::new();
    let mut seen_class: Vec<u32> = Vec::new();
    let mut stamp = 0u32;

    for &u in &singletons {
        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            seen_class.fill(0);
            stamp = 1;
        }
        let mut placed = false;
        for &(_, w, _) in &adj[u] {
            if !is_singleton[w] || wl_colors[w] != wl_colors[u] {
                continue;
            }
            let cid = class_of[w];
            if cid == usize::MAX || seen_class[cid] == stamp {
                continue;
            }
            seen_class[cid] = stamp;
            let rep = true_classes[cid][0];
            if !external_adj_equal(&adj[u], &adj[rep], u, rep) {
                continue;
            }
            let prof = collect_edge_profile(&adj[u], rep);
            if let Some(ref expected) = true_intra[cid] {
                if &prof != expected {
                    continue;
                }
            } else {
                true_intra[cid] = Some(prof);
            }
            true_classes[cid].push(u);
            class_of[u] = cid;
            placed = true;
            break;
        }
        if !placed {
            let cid = true_classes.len();
            true_classes.push(vec![u]);
            true_intra.push(None);
            seen_class.push(0);
            class_of[u] = cid;
        }
    }

    blocks.extend(true_classes);
    blocks.sort_by_key(|b| b[0]);

    if !blocks.iter().any(|b| b.len() >= 2) {
        return None;
    }
    let mut block_of = vec![0usize; n];
    for (bi, b) in blocks.iter().enumerate() {
        for &q in b {
            block_of[q] = bi;
        }
    }
    Some(TwinBlockDecomposition { blocks, block_of })
}

/// Check whether layers are compatible with Engine B (uniform initial H, uniform Rx mixers,
/// and uniform diagonal layers) and whether global `X^{\otimes n}` (`Z_2`) symmetry holds.
fn check_engine_b_eligibility(layers: &[LayerOp], tol: f64) -> Option<bool> {
    let mut saw_first_sq = false;
    let mut z2_flip = true;
    for layer in layers {
        match layer {
            LayerOp::SingleQubit {
                uniform_rx,
                uniform_h,
                ..
            } => {
                if !saw_first_sq {
                    saw_first_sq = true;
                    if !*uniform_h {
                        // Engine B starts from |+^n> via leading H^{\otimes n}; allow |0^n> only when no H.
                        return None;
                    }
                } else if uniform_rx.is_none() {
                    return None;
                }
            }
            LayerOp::Diagonal { rz, cphase, .. } => {
                if !saw_first_sq {
                    // Diagonal on |0^n> is a global phase; only allow if all zero.
                    if rz.iter().any(|a| a.abs() > tol) || !cphase.is_empty() {
                        return None;
                    }
                }
                if !cphase.is_empty() {
                    z2_flip = false;
                }
                if rz.iter().any(|a| a.abs() > tol) {
                    // Uniform Rz breaks X^{\otimes n} symmetry.
                    let first = rz[0];
                    if rz.iter().any(|&a| (a - first).abs() > tol) {
                        return None;
                    }
                    z2_flip = false;
                }
            }
        }
    }
    if !saw_first_sq {
        return None;
    }
    Some(z2_flip)
}

/// Build the union adjacency graph across all diagonal layers and check uniform edge weights per layer.
fn extract_uniform_edge_graph(n: usize, layers: &[LayerOp], tol: f64) -> Option<Vec<Vec<usize>>> {
    let mut ref_edges: Option<HashSet<(usize, usize)>> = None;
    for layer in layers {
        let LayerOp::Diagonal { rzz, cphase, .. } = layer else {
            continue;
        };
        for list in [rzz, cphase] {
            if list.is_empty() {
                continue;
            }
            let w0 = list[0].2;
            if list.iter().any(|&(_, _, w)| (w - w0).abs() > tol) {
                return None;
            }
            let set: HashSet<(usize, usize)> = list.iter().map(|&(u, v, _)| (u, v)).collect();
            if let Some(ref existing) = ref_edges {
                if existing != &set {
                    return None;
                }
            } else {
                ref_edges = Some(set);
            }
        }
    }
    let edges = ref_edges?;
    let mut adj = vec![Vec::new(); n];
    for (u, v) in edges {
        adj[u].push(v);
        adj[v].push(u);
    }
    for nbrs in &mut adj {
        nbrs.sort_unstable();
    }
    Some(adj)
}

fn detect_ring(n: usize, adj: &[Vec<usize>]) -> Option<(Vec<usize>, Vec<usize>)> {
    if !(5..=31).contains(&n) || !adj.iter().all(|a| a.len() == 2) {
        return None;
    }
    let mut order = Vec::with_capacity(n);
    let mut visited = vec![false; n];
    let mut prev = usize::MAX;
    let mut cur = 0usize;
    for _ in 0..n {
        if visited[cur] {
            return None;
        }
        visited[cur] = true;
        order.push(cur);
        let next = if adj[cur][0] == prev {
            adj[cur][1]
        } else {
            adj[cur][0]
        };
        prev = cur;
        cur = next;
    }
    if cur != 0 {
        return None;
    }
    let mut pos_of = vec![0usize; n];
    for (pos, &q) in order.iter().enumerate() {
        pos_of[q] = pos;
    }
    Some((order, pos_of))
}

fn verify_torus_embedding(lx: usize, ly: usize, order: &[usize], adj: &[Vec<usize>]) -> bool {
    let n = lx * ly;
    if order.len() != n {
        return false;
    }
    let mut seen = vec![false; n];
    for &q in order {
        if q >= n || seen[q] {
            return false;
        }
        seen[q] = true;
    }
    for r in 0..ly {
        for c in 0..lx {
            let u = order[r * lx + c];
            let expected = [
                order[r * lx + (c + 1) % lx],
                order[r * lx + (c + lx - 1) % lx],
                order[((r + 1) % ly) * lx + c],
                order[((r + ly - 1) % ly) * lx + c],
            ];
            let mut exp_sorted = expected.to_vec();
            exp_sorted.sort_unstable();
            exp_sorted.dedup();
            if exp_sorted != adj[u] {
                return false;
            }
        }
    }
    true
}

fn detect_torus(n: usize, adj: &[Vec<usize>]) -> Option<(usize, usize, Vec<usize>, Vec<usize>)> {
    if !(9..=31).contains(&n) || !adj.iter().all(|a| a.len() == 4) {
        return None;
    }
    // Check identity ordering first across factorizations (lx, ly) with lx >= 3, ly >= 3.
    let id_order: Vec<usize> = (0..n).collect();
    for ly in 3..=n {
        if !n.is_multiple_of(ly) {
            continue;
        }
        let lx = n / ly;
        if lx < 3 {
            continue;
        }
        if verify_torus_embedding(lx, ly, &id_order, adj) {
            let pos_of = id_order.clone();
            return Some((lx, ly, id_order, pos_of));
        }
    }

    // General vertex-permuted torus discovery: choose orthogonal basis directions (dx, dy) at vertex 0.
    let nbr0 = &adj[0];
    for ix in 0..4 {
        for iy in 0..4 {
            if ix == iy {
                continue;
            }
            let u_x = nbr0[ix];
            let u_y = nbr0[iy];
            // Trace straight x-geodesic starting 0 -> u_x -> ...
            // Along a straight torus geodesic, consecutive vertices u -> v -> w have NO common neighbor with u
            // except v (wait: v IS the common neighbor, so u and w share ONLY v as common neighbor when lx != 4).
            let trace_line = |start: usize, first: usize| -> Option<Vec<usize>> {
                let mut line = vec![start, first];
                let mut prev = start;
                let mut cur = first;
                for _ in 2..=n {
                    // Pick neighbor `nxt` of `cur` (`nxt != prev`) that shares the fewest common neighbors with `prev`.
                    let mut best_nxt = None;
                    let mut best_common = usize::MAX;
                    for &cand in &adj[cur] {
                        if cand == prev {
                            continue;
                        }
                        let common = adj[cand]
                            .iter()
                            .filter(|&&z| adj[prev].binary_search(&z).is_ok())
                            .count();
                        if common < best_common {
                            best_common = common;
                            best_nxt = Some(cand);
                        }
                    }
                    let nxt = best_nxt?;
                    if nxt == start {
                        return Some(line);
                    }
                    if line.contains(&nxt) {
                        return None;
                    }
                    line.push(nxt);
                    prev = cur;
                    cur = nxt;
                }
                None
            };
            let Some(row0) = trace_line(0, u_x) else {
                continue;
            };
            let lx = row0.len();
            if lx < 3 || !n.is_multiple_of(lx) {
                continue;
            }
            let ly = n / lx;
            if ly < 3 {
                continue;
            }
            let Some(col0) = trace_line(0, u_y) else {
                continue;
            };
            if col0.len() != ly {
                continue;
            }
            let mut grid = vec![usize::MAX; n];
            grid[..lx].copy_from_slice(&row0[..lx]);
            for r in 0..ly {
                grid[r * lx] = col0[r];
            }
            let mut ok = true;
            for r in 1..ly {
                for c in 1..lx {
                    let left = grid[r * lx + c - 1];
                    let up = grid[(r - 1) * lx + c];
                    let diag = grid[(r - 1) * lx + c - 1];
                    let common: Vec<usize> = adj[left]
                        .iter()
                        .copied()
                        .filter(|&w| w != diag && adj[up].binary_search(&w).is_ok())
                        .collect();
                    if common.len() != 1 {
                        ok = false;
                        break;
                    }
                    grid[r * lx + c] = common[0];
                }
                if !ok {
                    break;
                }
            }
            if ok && verify_torus_embedding(lx, ly, &grid, adj) {
                let mut pos_of = vec![0usize; n];
                for (pos, &q) in grid.iter().enumerate() {
                    pos_of[q] = pos;
                }
                return Some((lx, ly, grid, pos_of));
            }
        }
    }
    None
}

/// Initial filter with no heap allocation: when every qubit already carries a distinct
/// local signature hash, no non-trivial qubit permutation automorphism can exist.
fn all_local_hashes_distinct(n: usize, layers: &[LayerOp], inv_tol: f64) -> bool {
    if n > 64 {
        return false;
    }
    let mut hashes = [0xcbf2_9ce4_8422_2325u64; 64];
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(FNV_PRIME);
    };
    for (li, layer) in layers.iter().enumerate() {
        match layer {
            LayerOp::Diagonal { rz, .. } => {
                for (q, &a) in rz.iter().enumerate() {
                    let qa = quantize(a, inv_tol);
                    if qa != 0 {
                        mix(&mut hashes[q], li as u64);
                        mix(&mut hashes[q], 10);
                        mix(&mut hashes[q], qa as u64);
                    }
                }
            }
            LayerOp::SingleQubit { tags, .. } => {
                for (q, &(t, b)) in tags.iter().enumerate() {
                    mix(&mut hashes[q], li as u64);
                    mix(&mut hashes[q], t as u64);
                    mix(&mut hashes[q], b);
                }
            }
        }
    }
    let slice = &mut hashes[..n];
    slice.sort_unstable();
    slice.windows(2).all(|w| w[0] != w[1])
}

fn permutation_cycles(perm: &[usize]) -> (u32, bool) {
    let n = perm.len();
    let mut visited = [false; 32];
    let mut cycles = 0u32;
    let mut all_even = true;
    for start in 0..n {
        if visited[start] {
            continue;
        }
        let mut cur = start;
        let mut len = 0usize;
        while !visited[cur] {
            visited[cur] = true;
            cur = perm[cur];
            len += 1;
        }
        cycles += 1;
        if len % 2 == 1 {
            all_even = false;
        }
    }
    (cycles, all_even)
}

/// Exact orbit count via Burnside's lemma in `O(|G| * n)` without enumerating `2^n` states.
pub(super) fn burnside_orbit_count(sym: &DetectedSymmetry, n: usize) -> Option<usize> {
    match sym {
        DetectedSymmetry::TwinBlocks(decomp) => {
            let mut total = 1usize;
            for b in &decomp.blocks {
                total = total.checked_mul(b.len() + 1)?;
            }
            Some(total)
        }
        DetectedSymmetry::Ring { z2_flip, .. } => {
            if n > 31 {
                return None;
            }
            let mut perm = [0usize; 32];
            let mut fixed_sum = 0u128;
            let mut group_size = 0u128;
            let flips: &[bool] = if *z2_flip { &[false, true] } else { &[false] };
            for &flip in flips {
                for refl in [false, true] {
                    for shift in 0..n {
                        for (i, slot) in perm.iter_mut().enumerate().take(n) {
                            let r = if refl { n - 1 - i } else { i };
                            *slot = (r + shift) % n;
                        }
                        let (cycles, all_even) = permutation_cycles(&perm[..n]);
                        if !flip || all_even {
                            fixed_sum += 1u128 << cycles;
                        }
                        group_size += 1;
                    }
                }
            }
            usize::try_from(fixed_sum / group_size).ok()
        }
        DetectedSymmetry::Torus {
            lx, ly, z2_flip, ..
        } => {
            if n > 31 || lx * ly != n {
                return None;
            }
            let mut perm = [0usize; 32];
            let mut fixed_sum = 0u128;
            let mut group_size = 0u128;
            let flips: &[bool] = if *z2_flip { &[false, true] } else { &[false] };
            for &flip in flips {
                for rx in [false, true] {
                    for ry in [false, true] {
                        for dy in 0..*ly {
                            for dx in 0..*lx {
                                for r in 0..*ly {
                                    for c in 0..*lx {
                                        let nr = if ry { ly - 1 - r } else { r };
                                        let nc = if rx { lx - 1 - c } else { c };
                                        let sr = (nr + dy) % ly;
                                        let sc = (nc + dx) % lx;
                                        perm[r * lx + c] = sr * lx + sc;
                                    }
                                }
                                let (cycles, all_even) = permutation_cycles(&perm[..n]);
                                if !flip || all_even {
                                    fixed_sum += 1u128 << cycles;
                                }
                                group_size += 1;
                            }
                        }
                    }
                }
            }
            usize::try_from(fixed_sum / group_size).ok()
        }
    }
}

pub(super) fn detect_symmetry(n: usize, layers: &[LayerOp], tol: f64) -> Option<DetectedSymmetry> {
    if n < 2 || layers.is_empty() {
        return None;
    }
    let inv_tol = (1.0 / tol).min(1e12);
    if all_local_hashes_distinct(n, layers, inv_tol) {
        return None;
    }
    let (init_colors, init_classes) = init_local_colors(n, layers, inv_tol);
    if init_classes == n {
        return None;
    }
    if let Some(twins) = detect_twin_blocks(n, layers, &init_colors, inv_tol) {
        return Some(DetectedSymmetry::TwinBlocks(twins));
    }
    if n <= 31
        && init_classes == 1
        && wl1_refine(n, layers, inv_tol, init_colors, init_classes).1 == 1
        && let Some(z2_flip) = check_engine_b_eligibility(layers, tol)
        && let Some(adj) = extract_uniform_edge_graph(n, layers, tol)
    {
        if let Some((order, pos_of)) = detect_ring(n, &adj) {
            return Some(DetectedSymmetry::Ring {
                order,
                pos_of,
                z2_flip,
            });
        }
        if let Some((lx, ly, order, pos_of)) = detect_torus(n, &adj) {
            return Some(DetectedSymmetry::Torus {
                lx,
                ly,
                order,
                pos_of,
                z2_flip,
            });
        }
    }
    None
}
