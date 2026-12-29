use std::collections::{BTreeMap, VecDeque};

use num_complex::Complex64;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::TensorNetworkBackend;
use super::expectation::{ScalarExpectationNetwork, expectation_zero_state};
use super::hypercut::plan_hypercut_reconf;
use super::plan::{
    HYPERCUT_CALLS, HYPERCUT_PEAK_THRESHOLD, HYPERCUT_TOTAL_THRESHOLD, TensorMeta, plan_pairs,
    plan_with_restarts,
};
use super::slice::replay_plan;
use super::tensor::Tensor;
use crate::backend::Backend;
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::Circuit;
use crate::gates::Gate;
use crate::limits::ResolvedLimits;
use crate::pauli::PauliTerm;

fn grid_2d_circuit(rows: usize, cols: usize, layers: usize, seed: u64) -> Circuit {
    let n = rows * cols;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(n, 0);
    for layer in 0..layers {
        for q in 0..n {
            c.add_gate(Gate::Ry(rng.random::<f64>() * std::f64::consts::TAU), &[q]);
            c.add_gate(Gate::Rz(rng.random::<f64>() * std::f64::consts::TAU), &[q]);
        }
        if layer % 2 == 0 {
            for parity in 0..2 {
                for r in 0..rows {
                    for col in (parity..cols.saturating_sub(1)).step_by(2) {
                        let q = r * cols + col;
                        c.add_gate(Gate::Cz, &[q, q + 1]);
                    }
                }
            }
        } else {
            for parity in 0..2 {
                for r in (parity..rows.saturating_sub(1)).step_by(2) {
                    for col in 0..cols {
                        let q = r * cols + col;
                        c.add_gate(Gate::Cz, &[q, q + cols]);
                    }
                }
            }
        }
    }
    c
}

fn regular_3_edges(n: usize, seed: u64) -> Vec<(usize, usize)> {
    assert!(n >= 4 && n.is_multiple_of(2));
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut edges: Vec<(usize, usize)> = Vec::with_capacity((3 * n) / 2);
    for i in 0..n {
        let j = (i + 1) % n;
        edges.push((i.min(j), i.max(j)));
    }
    let mut perm: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = rng.random_range(0..=i);
        perm.swap(i, j);
    }
    for pair in perm.as_chunks::<2>().0 {
        let e = (pair[0].min(pair[1]), pair[0].max(pair[1]));
        if !edges.contains(&e) {
            edges.push(e);
        }
    }
    edges.sort_unstable();
    edges.dedup();
    edges
}

fn qaoa_3reg_circuit(n: usize, p_layers: usize, seed: u64) -> (Circuit, Vec<(usize, usize)>) {
    let edges = regular_3_edges(n, seed);
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0xA5A5_5A5A);
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::H, &[q]);
    }
    for _ in 0..p_layers {
        let gamma = rng.random::<f64>() * std::f64::consts::PI;
        let beta = rng.random::<f64>() * std::f64::consts::PI;
        for &(u, v) in &edges {
            c.add_gate(Gate::Rzz(gamma), &[u, v]);
        }
        for q in 0..n {
            c.add_gate(Gate::Rx(beta), &[q]);
        }
    }
    (c, edges)
}

fn heavy_hex_edges(hex_rows: usize, hex_cols: usize, cap: usize) -> Vec<(usize, usize)> {
    let mut coord_to_id: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    let mut corner_edges = Vec::new();
    let mut get_id = |coord: (usize, usize)| -> usize {
        let next = coord_to_id.len();
        *coord_to_id.entry(coord).or_insert(next)
    };
    for r in 0..=hex_rows {
        for c in 0..=(2 * hex_cols + 1) {
            let u = get_id((r, c));
            if c < 2 * hex_cols + 1 {
                let v = get_id((r, c + 1));
                corner_edges.push((u, v));
            }
            if r < hex_rows && (r + c) % 2 == 0 {
                let v = get_id((r + 1, c));
                corner_edges.push((u, v));
            }
        }
    }
    let mut n = coord_to_id.len();
    let mut full_edges = Vec::with_capacity(corner_edges.len() * 2);
    for (u, v) in corner_edges {
        let mid = n;
        n += 1;
        full_edges.push((u, mid));
        full_edges.push((mid, v));
    }
    let mut adj = vec![Vec::new(); n];
    for &(u, v) in &full_edges {
        adj[u].push(v);
        adj[v].push(u);
    }
    let mut remap = vec![usize::MAX; n];
    let mut queue = VecDeque::new();
    let mut count = 0usize;
    remap[0] = 0;
    count += 1;
    queue.push_back(0);
    while let Some(u) = queue.pop_front() {
        for &v in &adj[u] {
            if remap[v] == usize::MAX && count < cap {
                remap[v] = count;
                count += 1;
                queue.push_back(v);
            }
        }
    }
    full_edges
        .into_iter()
        .filter(|&(u, v)| remap[u] != usize::MAX && remap[v] != usize::MAX)
        .map(|(u, v)| (remap[u].min(remap[v]), remap[u].max(remap[v])))
        .collect()
}

fn heavy_hex_circuit(
    hex_rows: usize,
    hex_cols: usize,
    n: usize,
    layers: usize,
    seed: u64,
) -> (Circuit, usize) {
    let edges = heavy_hex_edges(hex_rows, hex_cols, n);
    let mut deg = vec![0usize; n];
    let mut used_colors = vec![0u32; n];
    let mut color_layers: Vec<Vec<(usize, usize)>> = Vec::new();
    for &(u, v) in &edges {
        deg[u] += 1;
        deg[v] += 1;
        let busy = used_colors[u] | used_colors[v];
        let color = (!busy).trailing_zeros() as usize;
        used_colors[u] |= 1u32 << color;
        used_colors[v] |= 1u32 << color;
        if color >= color_layers.len() {
            color_layers.resize_with(color + 1, Vec::new);
        }
        color_layers[color].push((u, v));
    }
    let center = (0..n)
        .filter(|&q| deg[q] == 3)
        .min_by_key(|&q| q.abs_diff(n / 2))
        .unwrap_or(n / 2);

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(n, 0);
    for layer in 0..layers {
        for q in 0..n {
            c.add_gate(Gate::Ry(rng.random::<f64>() * std::f64::consts::TAU), &[q]);
            c.add_gate(Gate::Rz(rng.random::<f64>() * std::f64::consts::TAU), &[q]);
        }
        for &(u, v) in &color_layers[layer % color_layers.len()] {
            c.add_gate(Gate::Cz, &[u, v]);
        }
    }
    (c, center)
}

fn zero_amplitude_network(circuit: &Circuit) -> Vec<Tensor> {
    let mut tn = TensorNetworkBackend::new(42);
    tn.init(circuit.num_qubits, 0).unwrap();
    for inst in &circuit.instructions {
        tn.apply(inst).unwrap();
    }
    let mut tensors = tn.tensors;
    let bra_zero = vec![Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)];
    for &out_leg in &tn.output_legs {
        tensors.push(Tensor {
            data: bra_zero.clone(),
            shape: smallvec::smallvec![2],
            legs: smallvec::smallvec![out_leg],
        });
    }
    tensors
}

#[test]
fn test_hypercut_exact_parity_4x4_grid_and_20q_qaoa() {
    let grid = grid_2d_circuit(4, 4, 5, 42);
    let mut sv = StatevectorBackend::new(42);
    sv.init(grid.num_qubits, 0).unwrap();
    sv.apply_instructions(&grid.instructions).unwrap();
    let sv_amp0 = sv.export_statevector().unwrap()[0];
    let sv_z5 = sv.pauli_expectations(&[vec![PauliTerm::z(5)]]).unwrap()[0];

    let mut amp_net = zero_amplitude_network(&grid);
    let amp_metas: Vec<TensorMeta> = amp_net.iter().map(TensorMeta::of).collect();
    let amp_greedy = plan_pairs(amp_metas.clone(), None, usize::MAX, usize::MAX).unwrap();
    let amp_hc = plan_hypercut_reconf(&amp_metas, &amp_greedy).expect("hypercut plans 4x4 grid");
    let amp_res = replay_plan(&mut amp_net, &amp_hc);
    assert_eq!(amp_res.data.len(), 1);
    assert!(
        (amp_res.data[0] - sv_amp0).norm() < 1e-12,
        "4x4 <0|U|0> mismatch: {:?} vs {:?}",
        amp_res.data[0],
        sv_amp0
    );

    let mut z5_net = ScalarExpectationNetwork::for_observable(&grid, &[PauliTerm::z(5)]).unwrap();
    let z5_metas: Vec<TensorMeta> = z5_net.tensors.iter().map(TensorMeta::of).collect();
    let z5_greedy = plan_pairs(z5_metas.clone(), None, usize::MAX, usize::MAX).unwrap();
    let z5_hc = plan_hypercut_reconf(&z5_metas, &z5_greedy).expect("hypercut plans 4x4 <Z_5>");
    let z5_res = replay_plan(&mut z5_net.tensors, &z5_hc);
    assert!(
        (z5_res.data[0].re - sv_z5).abs() < 1e-12,
        "4x4 <Z_5> mismatch: {} vs {sv_z5}",
        z5_res.data[0].re
    );
    let end_to_end_z5 = expectation_zero_state(
        &grid,
        &[PauliTerm::z(5)],
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    assert!((end_to_end_z5 - sv_z5).abs() < 1e-12);

    let (qaoa, edges) = qaoa_3reg_circuit(20, 2, 42);
    let mut sv_q = StatevectorBackend::new(42);
    sv_q.init(qaoa.num_qubits, 0).unwrap();
    sv_q.apply_instructions(&qaoa.instructions).unwrap();
    let q_amp0 = sv_q.export_statevector().unwrap()[0];
    let (u, v) = edges[0];
    let zz = [PauliTerm::z(u), PauliTerm::z(v)];
    let sv_zz = sv_q.pauli_expectations(&[zz.to_vec()]).unwrap()[0];

    let mut q_amp_net = zero_amplitude_network(&qaoa);
    let q_amp_metas: Vec<TensorMeta> = q_amp_net.iter().map(TensorMeta::of).collect();
    let q_amp_greedy = plan_pairs(q_amp_metas.clone(), None, usize::MAX, usize::MAX).unwrap();
    let q_amp_hc =
        plan_hypercut_reconf(&q_amp_metas, &q_amp_greedy).expect("hypercut plans 20q QAOA");
    let q_amp_res = replay_plan(&mut q_amp_net, &q_amp_hc);
    assert!(
        (q_amp_res.data[0] - q_amp0).norm() < 1e-12,
        "20q QAOA <0|U|0> mismatch: {:?} vs {:?}",
        q_amp_res.data[0],
        q_amp0
    );

    let mut q_zz_net = ScalarExpectationNetwork::for_observable(&qaoa, &zz).unwrap();
    let q_zz_metas: Vec<TensorMeta> = q_zz_net.tensors.iter().map(TensorMeta::of).collect();
    let q_zz_greedy = plan_pairs(q_zz_metas.clone(), None, usize::MAX, usize::MAX).unwrap();
    let q_zz_hc =
        plan_hypercut_reconf(&q_zz_metas, &q_zz_greedy).expect("hypercut plans 20q QAOA <ZZ>");
    let q_zz_res = replay_plan(&mut q_zz_net.tensors, &q_zz_hc);
    assert!(
        (q_zz_res.data[0].re - sv_zz).abs() < 1e-12,
        "20q QAOA <Z_u Z_v> mismatch: {} vs {sv_zz}",
        q_zz_res.data[0].re
    );
}

#[test]
fn test_hypercut_plan_is_bit_identical_across_calls() {
    let grid = grid_2d_circuit(5, 5, 4, 42);
    let net = ScalarExpectationNetwork::for_observable(&grid, &[PauliTerm::z(12)]).unwrap();
    let a = plan_with_restarts(&net.tensors);
    let b = plan_with_restarts(&net.tensors);
    assert_eq!(a.pairs, b.pairs);
    assert_eq!(a.peak, b.peak);
    assert_eq!(a.total, b.total);

    let (hh, center) = heavy_hex_circuit(3, 3, 65, 9, 42);
    let hh_net = ScalarExpectationNetwork::for_observable(&hh, &[PauliTerm::z(center)]).unwrap();
    let ha = plan_with_restarts(&hh_net.tensors);
    let hb = plan_with_restarts(&hh_net.tensors);
    assert_eq!(ha.pairs, hb.pairs);
    assert_eq!(ha.peak, hb.peak);
    assert_eq!(ha.total, hb.total);
}

#[test]
fn test_hypercut_best_of_both_guard_never_exceeds_greedy_peak() {
    let grid = grid_2d_circuit(5, 5, 4, 42);
    let (qaoa, _) = qaoa_3reg_circuit(40, 2, 42);
    let (hh, center) = heavy_hex_circuit(3, 3, 65, 9, 42);
    let hea = crate::circuits::hardware_efficient_ansatz(30, 7, 42);

    let networks: Vec<Vec<Tensor>> = vec![
        ScalarExpectationNetwork::for_observable(&grid, &[PauliTerm::z(12)])
            .unwrap()
            .tensors,
        zero_amplitude_network(&qaoa),
        ScalarExpectationNetwork::for_observable(&hh, &[PauliTerm::z(center)])
            .unwrap()
            .tensors,
        ScalarExpectationNetwork::for_observable(&hea, &[PauliTerm::z(0), PauliTerm::z(15)])
            .unwrap()
            .tensors,
    ];

    for tensors in networks {
        let metas: Vec<TensorMeta> = tensors.iter().map(TensorMeta::of).collect();
        let greedy = plan_pairs(metas, None, usize::MAX, usize::MAX).unwrap();
        let planned = plan_with_restarts(&tensors);
        assert!(
            (planned.peak, planned.total) <= (greedy.peak, greedy.total),
            "planned ({}, {}) worse than greedy ({}, {})",
            planned.peak,
            planned.total,
            greedy.peak,
            greedy.total
        );
    }
}

#[test]
fn test_hypercut_achieves_peak_reduction_on_grid_and_qaoa() {
    let grid5 = grid_2d_circuit(5, 5, 5, 0xDEAD_BEEF);
    let grid5_net = ScalarExpectationNetwork::for_observable(&grid5, &[PauliTerm::x(12)]).unwrap();
    let grid5_metas: Vec<TensorMeta> = grid5_net.tensors.iter().map(TensorMeta::of).collect();
    let grid5_greedy = plan_pairs(grid5_metas.clone(), None, usize::MAX, usize::MAX).unwrap();
    assert!(
        grid5_greedy.peak >= HYPERCUT_PEAK_THRESHOLD,
        "5x5 d=5 <X_12> greedy peak {} below threshold",
        grid5_greedy.peak
    );
    let grid5_hc = plan_hypercut_reconf(&grid5_metas, &grid5_greedy).unwrap();
    assert!(
        grid5_hc.peak * 4 <= grid5_greedy.peak,
        "5x5 d=5 <X_12> expected >=4x peak reduction: greedy={}, hypercut={}",
        grid5_greedy.peak,
        grid5_hc.peak
    );

    let (qaoa40, _) = qaoa_3reg_circuit(40, 2, 0xDEAD_BEEF);
    let qaoa_net = zero_amplitude_network(&qaoa40);
    let qaoa_metas: Vec<TensorMeta> = qaoa_net.iter().map(TensorMeta::of).collect();
    let qaoa_greedy = plan_pairs(qaoa_metas.clone(), None, usize::MAX, usize::MAX).unwrap();
    let qaoa_hc = plan_hypercut_reconf(&qaoa_metas, &qaoa_greedy).unwrap();
    assert!(
        qaoa_hc.peak * 4 <= qaoa_greedy.peak,
        "40q QAOA p=2 expected >=4x peak reduction: greedy={}, hypercut={}",
        qaoa_greedy.peak,
        qaoa_hc.peak
    );
}

#[test]
fn test_hypercut_skips_easy_1d_brickwork_below_threshold() {
    let easy = crate::circuits::brickwork_circuit(40, 8, 42);
    let net = ScalarExpectationNetwork::for_observable(&easy, &[PauliTerm::z(20)]).unwrap();
    let metas: Vec<TensorMeta> = net.tensors.iter().map(TensorMeta::of).collect();
    let greedy = plan_pairs(metas, None, usize::MAX, usize::MAX).unwrap();
    assert!(
        greedy.peak < HYPERCUT_PEAK_THRESHOLD,
        "1D brickwork peak {} unexpectedly crossed threshold",
        greedy.peak
    );

    let before = HYPERCUT_CALLS.with(std::cell::Cell::get);
    let planned = plan_with_restarts(&net.tensors);
    let after = HYPERCUT_CALLS.with(std::cell::Cell::get);
    assert_eq!(after, before, "HyperCut must be skipped below threshold");
    assert_eq!(planned.pairs, greedy.pairs);
    assert_eq!(planned.peak, greedy.peak);
    assert_eq!(planned.total, greedy.total);
}

// The light cone of `Z_0 Z_20` peaks under the peak threshold on every greedy step, so
// only the total sends it to the refinement.
#[test]
fn test_hypercut_runs_on_a_large_total_under_the_peak_threshold() {
    let hea = crate::circuits::hardware_efficient_ansatz(40, 6, 42);
    let net = ScalarExpectationNetwork::for_observable(&hea, &[PauliTerm::z(0), PauliTerm::z(20)])
        .unwrap();
    let metas: Vec<TensorMeta> = net.tensors.iter().map(TensorMeta::of).collect();
    let greedy = plan_pairs(metas, None, usize::MAX, usize::MAX).unwrap();
    assert!(greedy.peak < HYPERCUT_PEAK_THRESHOLD, "{}", greedy.peak);
    assert!(greedy.total >= HYPERCUT_TOTAL_THRESHOLD, "{}", greedy.total);

    HYPERCUT_CALLS.with(|calls| calls.set(0));
    let plan = plan_with_restarts(&net.tensors);
    assert_eq!(HYPERCUT_CALLS.with(|calls| calls.get()), 1);
    assert!(
        plan.total * 2 <= greedy.total,
        "refined total {} against greedy {}",
        plan.total,
        greedy.total
    );
}

// The plain network's greedy plan peaks at the refinement threshold while the
// fused one stays under it, so the fused plan is kept without a search. Fusing
// without statevector batching keeps the input the same on every cache size.
#[test]
fn test_a_cheap_fused_plan_skips_refining_the_plain_one() {
    use crate::circuit::fusion::{FusionProfile, fuse_circuit_for_backend};

    let hea = crate::circuits::hardware_efficient_ansatz(20, 7, 42);
    let terms = [PauliTerm::z(0), PauliTerm::z(10)];
    let greedy_peak = |net: &ScalarExpectationNetwork| {
        let metas: Vec<TensorMeta> = net.tensors.iter().map(TensorMeta::of).collect();
        plan_pairs(metas, None, usize::MAX, usize::MAX)
            .unwrap()
            .peak
    };
    let plain = ScalarExpectationNetwork::for_observable(&hea, &terms).unwrap();
    assert!(greedy_peak(&plain) >= HYPERCUT_PEAK_THRESHOLD);
    let fused = fuse_circuit_for_backend(&hea, true, 20, FusionProfile::Host, false);
    let fused = ScalarExpectationNetwork::for_observable(&fused, &terms).unwrap();
    assert!(greedy_peak(&fused) < HYPERCUT_PEAK_THRESHOLD);

    HYPERCUT_CALLS.with(|calls| calls.set(0));
    let (mut network, kept, plan) =
        super::expectation::plan_against_fused(plain, "plain", || Ok(Some((fused, "fused"))))
            .unwrap();
    assert_eq!(HYPERCUT_CALLS.with(|calls| calls.get()), 0);
    assert_eq!(kept, "fused");

    let mut sv = StatevectorBackend::new(42);
    sv.init(20, 0).unwrap();
    sv.apply_instructions(&hea.instructions).unwrap();
    let want = sv.pauli_expectations(&[terms.to_vec()]).unwrap()[0];
    let got = replay_plan(&mut network.tensors, &plan).data[0].re;
    assert!((got - want).abs() < 1e-10, "{got} against {want}");
}

#[test]
fn test_minfill_and_treesa_exact_parity_against_statevector() {
    use super::hypercut::plan_with_forced_treesa_for_test;
    use super::slice::{ContractionLimits, SlicePlan, choose_slices, contract_slices};
    use super::treesa::polish_sliced_treesa;
    use crate::limits::LimitSource;

    // 16q 4x4 d=5 grid <0|U|0> and <Z_5>, forced directly through Min-Fill + TreeSA.
    let grid = grid_2d_circuit(4, 4, 5, 42);
    let mut sv = StatevectorBackend::new(42);
    sv.init(grid.num_qubits, 0).unwrap();
    sv.apply_instructions(&grid.instructions).unwrap();
    let sv_amp0 = sv.export_statevector().unwrap()[0];
    let sv_z5 = sv.pauli_expectations(&[vec![PauliTerm::z(5)]]).unwrap()[0];

    let mut amp_net = zero_amplitude_network(&grid);
    let amp_metas: Vec<TensorMeta> = amp_net.iter().map(TensorMeta::of).collect();
    let amp_plan = plan_with_forced_treesa_for_test(&amp_metas).expect("forced TreeSA plans 4x4");
    let amp_plan2 = plan_with_forced_treesa_for_test(&amp_metas).expect("deterministic TreeSA");
    assert_eq!(amp_plan.pairs, amp_plan2.pairs);
    assert_eq!(amp_plan.peak, amp_plan2.peak);
    assert_eq!(amp_plan.total, amp_plan2.total);
    let amp_got = replay_plan(&mut amp_net, &amp_plan).data[0];
    assert!(
        (amp_got - sv_amp0).norm() < 1e-10,
        "4x4 forced TreeSA <0|U|0>: {amp_got:?} vs {sv_amp0:?}"
    );

    let mut z5_net = ScalarExpectationNetwork::for_observable(&grid, &[PauliTerm::z(5)]).unwrap();
    let z5_metas: Vec<TensorMeta> = z5_net.tensors.iter().map(TensorMeta::of).collect();
    let z5_plan = plan_with_forced_treesa_for_test(&z5_metas).expect("forced TreeSA plans <Z_5>");
    let z5_got = replay_plan(&mut z5_net.tensors, &z5_plan).data[0].re;
    assert!(
        (z5_got - sv_z5).abs() < 1e-10,
        "4x4 forced TreeSA <Z_5>: {z5_got} vs {sv_z5}"
    );

    // 20q QAOA p=2 amplitude forced through Min-Fill + TreeSA.
    let (qaoa, _) = qaoa_3reg_circuit(20, 2, 42);
    let mut sv_q = StatevectorBackend::new(42);
    sv_q.init(qaoa.num_qubits, 0).unwrap();
    sv_q.apply_instructions(&qaoa.instructions).unwrap();
    let sv_q_amp0 = sv_q.export_statevector().unwrap()[0];

    let mut q_net = zero_amplitude_network(&qaoa);
    let q_metas: Vec<TensorMeta> = q_net.iter().map(TensorMeta::of).collect();
    let q_plan = plan_with_forced_treesa_for_test(&q_metas).expect("forced TreeSA plans 20q QAOA");
    let q_got = replay_plan(&mut q_net, &q_plan).data[0];
    assert!(
        (q_got - sv_q_amp0).norm() < 1e-10,
        "20q QAOA forced TreeSA <0|U|0>: {q_got:?} vs {sv_q_amp0:?}"
    );

    // Sliced TreeSA polish parity on 16q HEA circuit.
    let hea16 = crate::circuits::hardware_efficient_ansatz(16, 5, 42);
    let terms = [PauliTerm::z(0), PauliTerm::z(8)];
    let mut sv_h = StatevectorBackend::new(42);
    sv_h.init(16, 0).unwrap();
    sv_h.apply_instructions(&hea16.instructions).unwrap();
    let sv_h_val = sv_h.pauli_expectations(&[terms.to_vec()]).unwrap()[0];
    let h_net = ScalarExpectationNetwork::for_observable(&hea16, &terms).unwrap();
    let h_metas: Vec<TensorMeta> = h_net.tensors.iter().map(TensorMeta::of).collect();
    let h_greedy = plan_pairs(h_metas.clone(), None, usize::MAX, usize::MAX).unwrap();
    let cap = (h_greedy.peak / 4).max(1);
    let limits = ContractionLimits {
        peak_cap: cap,
        peak_source: LimitSource::Request,
        slice_budget: 1 << 8,
        tolerance: None,
    };
    let sp = choose_slices(&h_metas, &h_greedy, limits).expect("hea16 slices");
    let (polished, pol_cost) = polish_sliced_treesa(&h_metas, &h_greedy, sp.legs(), sp.count, cap)
        .expect("polish_sliced_treesa must produce a valid cap-fitting plan");
    let (polished2, _) = polish_sliced_treesa(&h_metas, &h_greedy, sp.legs(), sp.count, cap)
        .expect("polish_sliced_treesa must be deterministic");
    assert_eq!(polished.pairs, polished2.pairs);
    assert!(pol_cost.peak <= cap);
    let dims: Vec<usize> = sp
        .legs()
        .iter()
        .map(|&l| {
            h_metas
                .iter()
                .find_map(|m| m.legs.iter().position(|&x| x == l).map(|i| m.shape[i]))
                .unwrap()
        })
        .collect();
    let polished_sp = SlicePlan::from_legs(sp.legs(), &dims, pol_cost.peak);
    let got = contract_slices(&h_net.tensors, &polished, &polished_sp, cap).data[0].re;
    assert!(
        (got - sv_h_val).abs() < 1e-10,
        "sliced TreeSA polish mismatch: {got} vs {sv_h_val}"
    );
}

#[test]
fn test_treesa_skipped_on_guard_circuits_and_improves_hard_circuits() {
    use super::plan::plan_network;
    use super::treesa::TREESA_CALLS;
    use crate::circuit::fusion::{FusionProfile, fuse_circuit_for_backend};

    const SEED: u64 = 0xDEAD_BEEF;

    let hea50_6 = crate::circuits::hardware_efficient_ansatz(50, 6, SEED);
    let hea50_7 = crate::circuits::hardware_efficient_ansatz(50, 7, SEED);
    let mut net6 =
        ScalarExpectationNetwork::for_observable(&hea50_6, &[PauliTerm::z(0), PauliTerm::z(25)])
            .unwrap()
            .tensors;
    let mut net7 =
        ScalarExpectationNetwork::for_observable(&hea50_7, &[PauliTerm::z(0), PauliTerm::z(25)])
            .unwrap()
            .tensors;

    TREESA_CALLS.with(|c| c.set(0));
    let p6 = plan_network(&mut net6);
    let p7 = plan_network(&mut net7);
    assert_eq!(TREESA_CALLS.with(std::cell::Cell::get), 0);
    assert!(p6.peak <= (1 << 16));
    assert!(
        p7.peak <= (1 << 16),
        "Min-Fill should bring hea(50,7) peak to <= 2^16, got {}",
        p7.peak
    );

    // `plan_against_fused` on hea(50,6) stays below TreeSA threshold and at or
    // below 2^16 peak across both plain and cache-independent fused circuits.
    let fused6_circ = fuse_circuit_for_backend(&hea50_6, true, 50, FusionProfile::Host, false);
    let plain6 =
        ScalarExpectationNetwork::for_observable(&hea50_6, &[PauliTerm::z(0), PauliTerm::z(25)])
            .unwrap();
    let fused6 = ScalarExpectationNetwork::for_observable(
        &fused6_circ,
        &[PauliTerm::z(0), PauliTerm::z(25)],
    )
    .unwrap();
    TREESA_CALLS.with(|c| c.set(0));
    let (_, _, plan6_fused) =
        super::expectation::plan_against_fused(plain6, (), || Ok(Some((fused6, ())))).unwrap();
    assert_eq!(TREESA_CALLS.with(std::cell::Cell::get), 0);
    assert!(
        plan6_fused.peak <= (1 << 16),
        "hea(50,6) plan_against_fused peak must stay <= 2^16, got {}",
        plan6_fused.peak
    );

    // `plan_against_fused` runs TreeSA at most once on the winning network.
    let hea50_10 = crate::circuits::hardware_efficient_ansatz(50, 10, SEED);
    let terms50 = [PauliTerm::z(0), PauliTerm::z(25)];
    let plain50 = ScalarExpectationNetwork::for_observable(&hea50_10, &terms50).unwrap();
    let fused50_circ = fuse_circuit_for_backend(&hea50_10, true, 50, FusionProfile::Host, false);
    let fused50 = ScalarExpectationNetwork::for_observable(&fused50_circ, &terms50).unwrap();
    TREESA_CALLS.with(|c| c.set(0));
    let _ =
        super::expectation::plan_against_fused(plain50, (), || Ok(Some((fused50, ())))).unwrap();
    assert_eq!(
        TREESA_CALLS.with(std::cell::Cell::get),
        1,
        "plan_against_fused must run TreeSA once on the winning network, not twice"
    );

    let grid6 = grid_2d_circuit(6, 6, 6, SEED);
    let mut g6_net = ScalarExpectationNetwork::for_observable(&grid6, &[PauliTerm::x(14)])
        .unwrap()
        .tensors;
    TREESA_CALLS.with(|c| c.set(0));
    let g6_plan = plan_network(&mut g6_net);
    assert_eq!(TREESA_CALLS.with(std::cell::Cell::get), 1);
    assert!(
        g6_plan.peak <= (1 << 23),
        "TreeSA should cut 6x6 d=6 <X14> peak to <= 2^23, got {}",
        g6_plan.peak
    );
}

fn rxx_fused_gate(theta: f64) -> Gate {
    let c = Complex64::new((theta * 0.5).cos(), 0.0);
    let s = Complex64::new(0.0, -(theta * 0.5).sin());
    let z = Complex64::new(0.0, 0.0);
    Gate::Fused2q(Box::new([
        [c, z, z, s],
        [z, c, s, z],
        [z, s, c, z],
        [s, z, z, c],
    ]))
}

fn ryy_fused_gate(theta: f64) -> Gate {
    let c = Complex64::new((theta * 0.5).cos(), 0.0);
    let s = Complex64::new(0.0, -(theta * 0.5).sin());
    let ns = -s;
    let z = Complex64::new(0.0, 0.0);
    Gate::Fused2q(Box::new([
        [c, z, z, ns],
        [z, c, s, z],
        [z, s, c, z],
        [ns, z, z, c],
    ]))
}

fn iswap_fused_gate() -> Gate {
    let z = Complex64::new(0.0, 0.0);
    let one = Complex64::new(1.0, 0.0);
    let i = Complex64::new(0.0, 1.0);
    Gate::Fused2q(Box::new([
        [one, z, z, z],
        [z, z, i, z],
        [z, i, z, z],
        [z, z, z, one],
    ]))
}

fn kron_2x2(a: [[Complex64; 2]; 2], b: [[Complex64; 2]; 2]) -> [[Complex64; 4]; 4] {
    let mut out = [[Complex64::new(0.0, 0.0); 4]; 4];
    for r0 in 0..2 {
        for c0 in 0..2 {
            for r1 in 0..2 {
                for c1 in 0..2 {
                    out[r0 * 2 + r1][c0 * 2 + c1] = a[r0][c0] * b[r1][c1];
                }
            }
        }
    }
    out
}

fn mat_mul_4x4(a: [[Complex64; 4]; 4], b: [[Complex64; 4]; 4]) -> [[Complex64; 4]; 4] {
    let mut out = [[Complex64::new(0.0, 0.0); 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            let mut sum = Complex64::new(0.0, 0.0);
            for k in 0..4 {
                sum += a[r][k] * b[k][c];
            }
            out[r][c] = sum;
        }
    }
    out
}

#[test]
fn test_low_rank4_split_exact_parity_against_statevector() {
    use super::plan::split_low_rank4;

    let cu_u = Gate::Ry(0.83).matrix_2x2();
    let cu_v = Gate::Rz(1.17).matrix_2x2();
    let cu_mat = [
        [
            cu_u[0][0] * cu_v[0][0] + cu_u[0][1] * cu_v[1][0],
            cu_u[0][0] * cu_v[0][1] + cu_u[0][1] * cu_v[1][1],
        ],
        [
            cu_u[1][0] * cu_v[0][0] + cu_u[1][1] * cu_v[1][0],
            cu_u[1][0] * cu_v[0][1] + cu_u[1][1] * cu_v[1][1],
        ],
    ];

    // Separable rank-1 Fused2q: Rx(0.9) tensor Ry(1.3).
    let sep_gate = Gate::Fused2q(Box::new(kron_2x2(
        Gate::Rx(0.9).matrix_2x2(),
        Gate::Ry(1.3).matrix_2x2(),
    )));

    // 1q-dressed rank-2 Fused2q: (Ry(0.5) tensor Rz(0.7)) * CX * (Rx(1.1) tensor H).
    let left_1q = kron_2x2(Gate::Ry(0.5).matrix_2x2(), Gate::Rz(0.7).matrix_2x2());
    let right_1q = kron_2x2(Gate::Rx(1.1).matrix_2x2(), Gate::H.matrix_2x2());
    let dressed_cx = Gate::Fused2q(Box::new(mat_mul_4x4(
        left_1q,
        mat_mul_4x4(Gate::Cx.matrix_4x4(), right_1q),
    )));

    // Reversed Cu(1, 0) where qubit 1 controls qubit 0.
    let mut rev_cu_circ = Circuit::new(2, 0);
    rev_cu_circ.add_gate(Gate::Cu(Box::new(cu_mat)), &[1, 0]);
    let mut rev_cu_mat = [[Complex64::new(0.0, 0.0); 4]; 4];
    for col in 0..4 {
        let mut sv = StatevectorBackend::new(42);
        sv.init(2, 0).unwrap();
        if (col & 2) != 0 {
            sv.apply(&crate::circuit::Instruction::Gate {
                gate: Gate::X,
                targets: smallvec::smallvec![0],
            })
            .unwrap();
        }
        if (col & 1) != 0 {
            sv.apply(&crate::circuit::Instruction::Gate {
                gate: Gate::X,
                targets: smallvec::smallvec![1],
            })
            .unwrap();
        }
        sv.apply_instructions(&rev_cu_circ.instructions).unwrap();
        let state = sv.export_statevector().unwrap();
        for (dst, &amp) in rev_cu_mat.iter_mut().zip(&state) {
            dst[col] = amp;
        }
    }
    let rev_cu_gate = Gate::Fused2q(Box::new(rev_cu_mat));

    let mut c = Circuit::new(6, 0);
    for q in 0..6 {
        c.add_gate(Gate::Ry(0.3 + 0.17 * q as f64), &[q]);
        c.add_gate(Gate::Rz(0.2 + 0.23 * q as f64), &[q]);
    }
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Cx, &[2, 1]);
    c.add_gate(Gate::Cu(Box::new(cu_mat)), &[2, 3]);
    c.add_gate(rev_cu_gate, &[3, 4]);
    c.add_gate(rxx_fused_gate(0.73), &[4, 5]);
    c.add_gate(ryy_fused_gate(1.12), &[0, 2]);
    c.add_gate(sep_gate, &[1, 4]);
    c.add_gate(dressed_cx, &[3, 5]);
    c.add_gate(Gate::Swap, &[0, 3]);
    c.add_gate(iswap_fused_gate(), &[2, 5]);

    let mut sv = StatevectorBackend::new(42);
    sv.init(6, 0).unwrap();
    sv.apply_instructions(&c.instructions).unwrap();
    let sv_state = sv.export_statevector().unwrap();
    let obs = [PauliTerm::z(0), PauliTerm::x(3), PauliTerm::y(5)];
    let sv_exp = sv.pauli_expectations(&[obs.to_vec()]).unwrap()[0];

    let mut amp_net = zero_amplitude_network(&c);
    let orig_len = amp_net.len();
    assert!(split_low_rank4(&mut amp_net));
    assert!(amp_net.len() > orig_len);
    // Tail bra projectors keep their original slot indices.
    for tensor in &amp_net[(orig_len - 6)..orig_len] {
        assert_eq!(tensor.shape.as_slice(), &[2]);
    }
    let amp_plan = plan_with_restarts(&amp_net);
    let amp_val = replay_plan(&mut amp_net, &amp_plan).data[0];
    assert!(
        (amp_val - sv_state[0]).norm() < 1e-12,
        "split <0|U|0> mismatch: {amp_val} vs {}",
        sv_state[0]
    );

    let mut exp_net = ScalarExpectationNetwork::for_observable(&c, &obs).unwrap();
    assert!(split_low_rank4(&mut exp_net.tensors));
    let exp_plan = plan_with_restarts(&exp_net.tensors);
    let exp_val = replay_plan(&mut exp_net.tensors, &exp_plan).data[0].re;
    assert!(
        (exp_val - sv_exp).abs() < 1e-12,
        "split expectation mismatch: {exp_val} vs {sv_exp}"
    );
}

#[test]
fn test_low_rank4_split_factor_shapes_and_full_rank_non_split() {
    use super::plan::split_low_rank4;

    let make_tensor = |mat: [[Complex64; 4]; 4]| Tensor {
        data: mat.as_flattened().to_vec(),
        shape: smallvec::smallvec![2, 2, 2, 2],
        legs: smallvec::smallvec![0, 1, 2, 3],
    };

    // Rank-1 separable Fused2q splits into two [2, 2] tensors with no bond leg.
    let sep = kron_2x2(Gate::Rx(0.6).matrix_2x2(), Gate::H.matrix_2x2());
    let mut sep_net = vec![make_tensor(sep)];
    assert!(split_low_rank4(&mut sep_net));
    assert_eq!(sep_net.len(), 2);
    assert_eq!(sep_net[0].shape.as_slice(), &[2, 2]);
    assert_eq!(sep_net[0].legs.as_slice(), &[0, 2]);
    assert_eq!(sep_net[1].shape.as_slice(), &[2, 2]);
    assert_eq!(sep_net[1].legs.as_slice(), &[1, 3]);

    // Rank-2 gates (CX, reversed CX, Rxx, Ryy, 1q-dressed Fused2q) split into two [2, 2, 2] tensors.
    let mut rev_cx = [[Complex64::new(0.0, 0.0); 4]; 4];
    rev_cx[0][0] = Complex64::new(1.0, 0.0);
    rev_cx[1][3] = Complex64::new(1.0, 0.0);
    rev_cx[2][2] = Complex64::new(1.0, 0.0);
    rev_cx[3][1] = Complex64::new(1.0, 0.0);
    let dressed_rxx = mat_mul_4x4(
        kron_2x2(Gate::Ry(0.4).matrix_2x2(), Gate::Rx(0.8).matrix_2x2()),
        mat_mul_4x4(
            rxx_fused_gate(0.9).matrix_4x4(),
            kron_2x2(Gate::Rz(1.2).matrix_2x2(), Gate::H.matrix_2x2()),
        ),
    );
    for mat in [
        Gate::Cx.matrix_4x4(),
        rev_cx,
        rxx_fused_gate(0.7).matrix_4x4(),
        ryy_fused_gate(0.7).matrix_4x4(),
        dressed_rxx,
    ] {
        let mut net = vec![make_tensor(mat)];
        assert!(split_low_rank4(&mut net));
        assert_eq!(net.len(), 2);
        assert_eq!(net[0].shape.as_slice(), &[2, 2, 2]);
        assert_eq!(net[1].shape.as_slice(), &[2, 2, 2]);
        assert_eq!(net[0].legs[2], net[1].legs[0]);
        assert_eq!(net[0].legs[2], 4);
    }

    // Rank-4 SWAP and iSWAP must remain unsplit.
    for mat in [Gate::Swap.matrix_4x4(), iswap_fused_gate().matrix_4x4()] {
        let mut net = vec![make_tensor(mat)];
        assert!(!split_low_rank4(&mut net));
        assert_eq!(net.len(), 1);
        assert_eq!(net[0].shape.as_slice(), &[2, 2, 2, 2]);
    }
}

#[test]
fn test_low_rank4_split_reduces_peak_on_2d_cx_and_rxx_qaoa() {
    use super::plan::plan_network;

    // 6x6 depth-6 CX grid amplitude via plan_network.
    let mut cx_grid = grid_2d_circuit(6, 6, 6, 0xDEAD_BEEF);
    for inst in &mut cx_grid.instructions {
        if let crate::circuit::Instruction::Gate { gate, .. } = inst
            && matches!(gate, Gate::Cz)
        {
            *gate = Gate::Cx;
        }
    }
    let dense_cx = zero_amplitude_network(&cx_grid);
    let dense_cx_peak = plan_with_restarts(&dense_cx).peak;
    let mut planned_cx = dense_cx;
    let split_cx_plan = plan_network(&mut planned_cx);
    assert!(
        split_cx_plan.peak * 4 <= dense_cx_peak,
        "expected >=4x peak drop on 6x6 CX grid: split={} dense={dense_cx_peak}",
        split_cx_plan.peak
    );

    // 30q Rxx-QAOA p=3 amplitude via plan_network.
    let edges = regular_3_edges(30, 42);
    let mut c = Circuit::new(30, 0);
    for q in 0..30 {
        c.add_gate(Gate::Ry(0.6), &[q]);
    }
    for layer in 0..3 {
        for &(u, v) in &edges {
            c.add_gate(rxx_fused_gate(0.4 + 0.15 * layer as f64), &[u, v]);
        }
        for q in 0..30 {
            c.add_gate(Gate::Rz(0.3 + 0.1 * layer as f64), &[q]);
        }
    }
    let dense_qaoa = zero_amplitude_network(&c);
    let dense_qaoa_peak = plan_with_restarts(&dense_qaoa).peak;
    let mut planned_qaoa = dense_qaoa;
    let split_qaoa_plan = plan_network(&mut planned_qaoa);
    assert!(
        split_qaoa_plan.peak * 4 <= dense_qaoa_peak,
        "expected >=4x peak drop on 30q Rxx-QAOA p=3: split={} dense={dense_qaoa_peak}",
        split_qaoa_plan.peak
    );

    // Amplitude query parity with low-rank splitting on 14q Rxx-QAOA p=3.
    let edges14 = regular_3_edges(14, 7);
    let mut c14 = Circuit::new(14, 0);
    for q in 0..14 {
        c14.add_gate(Gate::Ry(0.5), &[q]);
    }
    for layer in 0..3 {
        for &(u, v) in &edges14 {
            c14.add_gate(rxx_fused_gate(0.35 + 0.1 * layer as f64), &[u, v]);
        }
        for q in 0..14 {
            c14.add_gate(Gate::Rz(0.25 + 0.1 * layer as f64), &[q]);
        }
    }
    let mut sv = StatevectorBackend::new(42);
    sv.init(14, 0).unwrap();
    sv.apply_instructions(&c14.instructions).unwrap();
    let sv_vec = sv.export_statevector().unwrap();

    let mut tn = TensorNetworkBackend::new(42);
    tn.init(14, 0).unwrap();
    tn.apply_instructions(&c14.instructions).unwrap();
    let queries = vec![vec![false; 14], vec![true; 14]];
    let amps = tn.amplitudes_of(&queries).unwrap();
    assert!((amps[0] - sv_vec[0]).norm() < 1e-11);
    assert!((amps[1] - sv_vec[(1 << 14) - 1]).norm() < 1e-11);

    // 1D CX chains keep non-diagonal rank-2 gates unsplit in split_for_refinement.
    let hea_1d = crate::circuits::hardware_efficient_ansatz(12, 4, 42);
    let mut hea_net =
        ScalarExpectationNetwork::for_observable(&hea_1d, &[PauliTerm::z(0), PauliTerm::z(6)])
            .unwrap()
            .tensors;
    let orig_len = hea_net.len();
    assert_eq!(super::plan::split_for_refinement(&mut hea_net), 0);
    assert_eq!(hea_net.len(), orig_len);
}

#[test]
fn test_low_rank4_edge_cases_norms_non_hermitian_and_non_finite() {
    use super::plan::{split_low_rank4, split_rank4_with_mode};
    use super::tensor::contract;

    let make_tensor = |data: Vec<Complex64>| Tensor {
        data,
        shape: smallvec::smallvec![2, 2, 2, 2],
        legs: smallvec::smallvec![0, 1, 2, 3],
    };

    // Small-norm full-rank tensors must not be misclassified as diagonal or low-rank.
    let swap = Gate::Swap.matrix_4x4();
    let small_swap: Vec<Complex64> = swap.as_flattened().iter().map(|&z| z * 1e-13).collect();
    let mut net = vec![make_tensor(small_swap)];
    assert!(!split_low_rank4(&mut net));
    assert_eq!(net.len(), 1);

    let mut near_id = [[Complex64::new(0.0, 0.0); 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            let id = if r == c {
                Complex64::new(1.0, 0.0)
            } else {
                Complex64::new(0.0, 0.0)
            };
            near_id[r][c] = (id + swap[r][c] * 1e-5) * 1e-7;
        }
    }
    let mut near_id_net = vec![make_tensor(near_id.as_flattened().to_vec())];
    assert!(!split_low_rank4(&mut near_id_net));
    assert_eq!(near_id_net.len(), 1);

    // Non-Hermitian asymmetric complex rank-2 tensor (A tensor B + C tensor D).
    let a = [
        [Complex64::new(1.2, -0.4), Complex64::new(0.3, 0.7)],
        [Complex64::new(-0.5, 0.2), Complex64::new(0.9, -1.1)],
    ];
    let b = [
        [Complex64::new(0.4, 0.8), Complex64::new(-0.6, 0.1)],
        [Complex64::new(1.3, -0.3), Complex64::new(0.2, 0.5)],
    ];
    let c_mat = [
        [Complex64::new(-0.7, 0.5), Complex64::new(0.8, -0.2)],
        [Complex64::new(0.1, 0.9), Complex64::new(-0.4, 0.6)],
    ];
    let d_mat = [
        [Complex64::new(0.6, -0.9), Complex64::new(0.5, 0.4)],
        [Complex64::new(-0.3, 0.7), Complex64::new(1.1, -0.8)],
    ];
    let ab = kron_2x2(a, b);
    let cd = kron_2x2(c_mat, d_mat);
    let mut asym = [[Complex64::new(0.0, 0.0); 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            asym[r][c] = ab[r][c] + cd[r][c];
        }
    }
    let orig_asym = make_tensor(asym.as_flattened().to_vec());
    let mut asym_net = vec![orig_asym.clone()];
    assert!(split_low_rank4(&mut asym_net));
    assert_eq!(asym_net.len(), 2);
    assert_eq!(asym_net[0].shape.as_slice(), &[2, 2, 2]);
    assert_eq!(asym_net[1].shape.as_slice(), &[2, 2, 2]);
    let rec = contract(&asym_net[0], &asym_net[1]);
    // Contracted legs order is [0, 2, 1, 3]; permute back to [0, 1, 2, 3].
    let rec_perm = super::tensor::transpose(&rec, &[0, 2, 1, 3]);
    for (got, want) in rec_perm.data.iter().zip(&orig_asym.data) {
        assert!((*got - *want).norm() < 1e-12, "got {got} vs want {want}");
    }

    // Zero tensor splits into two [2, 2] zero tensors with no bond leg.
    let mut zero_net = vec![make_tensor(vec![Complex64::new(0.0, 0.0); 16])];
    assert!(split_low_rank4(&mut zero_net));
    assert_eq!(zero_net.len(), 2);
    assert_eq!(zero_net[0].shape.as_slice(), &[2, 2]);
    assert_eq!(zero_net[1].shape.as_slice(), &[2, 2]);
    assert!(zero_net[0].data.iter().all(|z| z.norm_sqr() == 0.0));
    assert!(zero_net[1].data.iter().all(|z| z.norm_sqr() == 0.0));

    // Single-nonzero-column rank-1 tensor (column c = 1, i.e., o1 = 0, i1 = 1).
    let mut single_col = vec![Complex64::new(0.0, 0.0); 16];
    single_col[1] = Complex64::new(0.5, -0.3);
    single_col[3] = Complex64::new(-0.2, 0.8);
    single_col[9] = Complex64::new(1.1, 0.4);
    single_col[11] = Complex64::new(0.7, -0.6);
    let orig_sc = make_tensor(single_col);
    let mut sc_net = vec![orig_sc.clone()];
    assert!(split_rank4_with_mode(&mut sc_net, false) > 0);
    assert_eq!(sc_net.len(), 2);
    assert_eq!(sc_net[0].shape.as_slice(), &[2, 2]);
    assert_eq!(sc_net[1].shape.as_slice(), &[2, 2]);
    let rec_sc = super::tensor::transpose(&contract(&sc_net[0], &sc_net[1]), &[0, 2, 1, 3]);
    for (got, want) in rec_sc.data.iter().zip(&orig_sc.data) {
        assert!((*got - *want).norm() < 1e-12, "got {got} vs want {want}");
    }

    // Non-diagonal rank-1 separable Fused2q splits even when allow_non_diag_rank2 is false.
    let sep = kron_2x2(Gate::Rx(0.9).matrix_2x2(), Gate::Ry(1.3).matrix_2x2());
    let orig_sep = make_tensor(sep.as_flattened().to_vec());
    let mut sep_net = vec![orig_sep.clone()];
    assert!(split_rank4_with_mode(&mut sep_net, false) > 0);
    assert_eq!(sep_net.len(), 2);
    assert_eq!(sep_net[0].shape.as_slice(), &[2, 2]);
    assert_eq!(sep_net[1].shape.as_slice(), &[2, 2]);
    let rec_sep = super::tensor::transpose(&contract(&sep_net[0], &sep_net[1]), &[0, 2, 1, 3]);
    for (got, want) in rec_sep.data.iter().zip(&orig_sep.data) {
        assert!((*got - *want).norm() < 1e-12, "got {got} vs want {want}");
    }

    // Extreme-norm (1e-100 and 1e100) rank-2 Rxx tensors split accurately without overflow/underflow.
    let rxx = rxx_fused_gate(0.77).matrix_4x4();
    for scale in [1e-100_f64, 1e100_f64] {
        let scaled: Vec<Complex64> = rxx.as_flattened().iter().map(|&z| z * scale).collect();
        let orig = make_tensor(scaled);
        let mut s_net = vec![orig.clone()];
        assert!(split_low_rank4(&mut s_net));
        assert_eq!(s_net.len(), 2);
        assert_eq!(s_net[0].shape.as_slice(), &[2, 2, 2]);
        assert_eq!(s_net[1].shape.as_slice(), &[2, 2, 2]);
        let rec_s = super::tensor::transpose(&contract(&s_net[0], &s_net[1]), &[0, 2, 1, 3]);
        for (got, want) in rec_s.data.iter().zip(&orig.data) {
            assert!(
                (*got - *want).norm() <= 1e-12 * scale,
                "scale={scale:e}: got {got} vs want {want}"
            );
        }
    }

    // NaN and Inf tensors must not split or panic.
    let mut nan_data = rxx.as_flattened().to_vec();
    nan_data[0] = Complex64::new(f64::NAN, 0.0);
    let mut nan_net = vec![make_tensor(nan_data)];
    assert!(!split_low_rank4(&mut nan_net));
    assert_eq!(nan_net.len(), 1);

    let mut inf_data = rxx.as_flattened().to_vec();
    inf_data[5] = Complex64::new(0.0, f64::INFINITY);
    let mut inf_net = vec![make_tensor(inf_data)];
    assert!(!split_low_rank4(&mut inf_net));
    assert_eq!(inf_net.len(), 1);
}

#[test]
fn test_doubled_open_leg_1d_chain_does_not_trigger_non_diag_split() {
    use super::fuse::{STAGE_B_UNREFINED_MIN_TOTAL, plan_compacted_doubled};
    use super::plan::has_branching_2q_topology;

    // 14-qubit 1D CX HEA circuit with interior open qubit 7.
    let hea = crate::circuits::hardware_efficient_ansatz(14, 10, 42);
    let mut tn = TensorNetworkBackend::new(42);
    tn.init(14, 0).unwrap();
    tn.apply_instructions(&hea.instructions).unwrap();

    let (ket, bra_legs) = tn.extract_ket_cone(|q| q == 7, true);
    assert!(
        !has_branching_2q_topology(&ket),
        "1D HEA ket cone must not be classified as branching"
    );

    let (planned_net, _, _) =
        plan_compacted_doubled(ket, &bra_legs, |_| {}, Some(STAGE_B_UNREFINED_MIN_TOTAL));
    assert!(
        planned_net.iter().all(|t| t.shape.as_slice() != [2, 2, 2]),
        "1D CX open-leg RDM must not split non-diagonal CX into rank-3 factors"
    );

    // Numerical parity for reduced_density_matrix_1q(7) and subset_probabilities(&[7]).
    let mut sv = StatevectorBackend::new(42);
    sv.init(14, 0).unwrap();
    sv.apply_instructions(&hea.instructions).unwrap();
    let sv_rdm = sv.reduced_density_matrix_1q(7).unwrap();
    let tn_rdm = tn.reduced_density_matrix_1q(7).unwrap();
    for r in 0..2 {
        for c in 0..2 {
            assert!((tn_rdm[r][c] - sv_rdm[r][c]).norm() < 1e-11);
        }
    }
    let tn_sub = tn.subset_probabilities(&[7]).unwrap();
    assert!((tn_sub[0] - sv_rdm[0][0].re).abs() < 1e-11);
    assert!((tn_sub[1] - sv_rdm[1][1].re).abs() < 1e-11);

    // A 3-qubit gate on a 1D chain must not split a qubit wire into two components.
    let mut chain_3q = Circuit::new(6, 0);
    for q in 0..5 {
        chain_3q.add_gate(Gate::Cx, &[q, q + 1]);
    }
    chain_3q.add_gate(
        Gate::Mcu(Box::new(crate::gates::McuData {
            num_controls: 2,
            mat: Gate::X.matrix_2x2(),
        })),
        &[1, 2, 3],
    );
    for q in 0..5 {
        chain_3q.add_gate(Gate::Cx, &[q, q + 1]);
    }
    let mut tn3 = TensorNetworkBackend::new(42);
    tn3.init(6, 0).unwrap();
    tn3.apply_instructions(&chain_3q.instructions).unwrap();
    assert!(
        !has_branching_2q_topology(&tn3.tensors),
        "3-qubit gate on a 1D chain must preserve wire continuity"
    );
}

#[test]
fn test_rank1_disconnection_matches_unsliced_through_contract_slices() {
    use super::plan::split_low_rank4;
    use super::slice::{ContractionLimits, choose_slices, contract_slices};
    use crate::limits::LimitSource;

    let mut c = Circuit::new(8, 0);
    for layer in 0..3 {
        for q in 0..8 {
            c.add_gate(Gate::Ry(0.4 + 0.13 * (q + layer) as f64), &[q]);
            c.add_gate(Gate::Rz(0.25 + 0.19 * (q + layer) as f64), &[q]);
        }
        // Component A (qubits 0..5): higher peak so slicing targets it.
        for &(a, b) in &[(0, 1), (1, 2), (2, 3), (3, 4), (0, 2), (2, 4)] {
            c.add_gate(Gate::Cx, &[a, b]);
        }
        // Separable rank-1 bridge between component A and component B.
        if layer == 1 {
            let sep = Gate::Fused2q(Box::new(kron_2x2(
                Gate::Rx(0.8).matrix_2x2(),
                Gate::Ry(1.1).matrix_2x2(),
            )));
            c.add_gate(sep, &[4, 5]);
        }
        // Component B (qubits 5..8): smaller disjoint clean component.
        if layer < 2 {
            c.add_gate(Gate::Cx, &[5, 6]);
            c.add_gate(Gate::Cx, &[6, 7]);
        }
    }

    let mut sv = StatevectorBackend::new(42);
    sv.init(8, 0).unwrap();
    sv.apply_instructions(&c.instructions).unwrap();
    let want = sv.export_statevector().unwrap()[0];

    let mut net = zero_amplitude_network(&c);
    assert!(split_low_rank4(&mut net));
    let metas: Vec<TensorMeta> = net.iter().map(TensorMeta::of).collect();
    let plan = plan_with_restarts(&net);
    assert!(
        plan.peak >= 16,
        "expected peak >= 16 so half-peak cap slices component A, got {}",
        plan.peak
    );
    let limits = ContractionLimits {
        peak_cap: plan.peak / 2,
        peak_source: LimitSource::Request,
        slice_budget: 1 << 10,
        tolerance: None,
    };
    let slice_plan = choose_slices(&metas, &plan, limits).expect("slice plan for disconnected net");
    assert!(slice_plan.count >= 2);
    let sliced = contract_slices(&net, &plan, &slice_plan, limits.peak_cap);
    assert!(
        (sliced.data[0] - want).norm() < 1e-12,
        "sliced disconnected amplitude {} vs statevector {want}",
        sliced.data[0]
    );
}

#[test]
fn test_hypercut_dedup_determinism_and_non_pow2_dp() {
    use super::plan::{HYPERCUT_CALLS, TensorMeta};
    use super::reconf::{CoreTree, contract_subset_exact_or_greedy};

    // 1. Structurally identical simplified networks run HyperCut only once.
    let hea40 = crate::circuits::hardware_efficient_ansatz(40, 6, 42);
    let terms = [PauliTerm::z(0), PauliTerm::z(20)];
    let plain = ScalarExpectationNetwork::for_observable(&hea40, &terms).unwrap();
    let plain_dup = ScalarExpectationNetwork::for_observable(&hea40, &terms).unwrap();
    let plain_greedy = super::plan::greedy_plan(&plain.tensors);
    assert!(super::plan::needs_refinement(&plain_greedy));

    HYPERCUT_CALLS.with(|c| c.set(0));
    let (_, _, par_plan) =
        super::expectation::plan_against_fused(plain, (), || Ok(Some((plain_dup, ())))).unwrap();
    assert_eq!(
        HYPERCUT_CALLS.with(std::cell::Cell::get),
        1,
        "identical simplified graphs must run HyperCut once, not twice"
    );

    // 2. Parallel and serial execution produce identical plans.
    #[cfg(feature = "parallel")]
    {
        let run_par_vs_ser = || {
            let p1 = ScalarExpectationNetwork::for_observable(&hea40, &terms).unwrap();
            let p2 = ScalarExpectationNetwork::for_observable(&hea40, &terms).unwrap();
            super::expectation::plan_against_fused(p1, (), || Ok(Some((p2, ()))))
                .unwrap()
                .2
        };
        let ser_plan = crate::backend::with_serial_kernels(run_par_vs_ser);
        assert_eq!(par_plan, ser_plan);
    }
    let _ = par_plan;

    // 3. Split diagonal dominance skips fused HyperCut when plain already finishes
    // under FUSED_PLAN_TOTAL and keeps exact parity between parallel and serial.
    let mut grid20 = Circuit::new(20, 0);
    let mut rng = ChaCha8Rng::seed_from_u64(0xDEAD_BEEF);
    let half_pi = std::f64::consts::FRAC_PI_2;
    for cycle in 0..8 {
        for q in 0..20 {
            let g = match rng.random_range(0..3) {
                0 => Gate::Rx(half_pi),
                1 => Gate::Ry(half_pi),
                _ => Gate::T,
            };
            grid20.add_gate(g, &[q]);
        }
        let kind = cycle % 4;
        for r in 0..4 {
            for c in 0..5 {
                let q = r * 5 + c;
                if kind < 2 && c % 2 == kind && c + 1 < 5 {
                    grid20.add_gate(Gate::Cz, &[q, q + 1]);
                }
                if kind >= 2 && r % 2 == kind - 2 && r + 1 < 4 {
                    grid20.add_gate(Gate::Cz, &[q, q + 5]);
                }
            }
        }
    }
    let all_z: Vec<PauliTerm> = (0..20).map(PauliTerm::z).collect();
    let run_grid20 =
        || {
            let p = ScalarExpectationNetwork::for_observable(&grid20, &all_z).unwrap();
            super::expectation::plan_against_fused(p, (), || {
                match crate::circuit::fusion::fuse_circuit(&grid20, true) {
                    std::borrow::Cow::Owned(f) => {
                        let net = ScalarExpectationNetwork::for_observable(&f, &all_z)?;
                        Ok(Some((net, ())))
                    }
                    std::borrow::Cow::Borrowed(_) => Ok(None),
                }
            })
            .unwrap()
            .2
        };
    HYPERCUT_CALLS.with(|c| c.set(0));
    let g20_par = run_grid20();
    assert_eq!(
        HYPERCUT_CALLS.with(std::cell::Cell::get),
        1,
        "split diagonal plain network must skip fused HyperCut on 4x5 grid all-Z"
    );
    assert!(g20_par.peak <= 8192, "got peak {}", g20_par.peak);
    #[cfg(feature = "parallel")]
    {
        let g20_ser = crate::backend::with_serial_kernels(run_grid20);
        assert_eq!(g20_par, g20_ser);
    }

    // 4. Exercise general (qutrit dim = 3) incremental DP path.
    let leg_dim = vec![3usize; 6];
    let core_legs = vec![
        smallvec::smallvec![0, 1],
        smallvec::smallvec![1, 2],
        smallvec::smallvec![2, 3],
        smallvec::smallvec![3, 4],
        smallvec::smallvec![4, 5],
        smallvec::smallvec![0, 5],
    ];
    let core_elems = vec![9u128; 6];
    let comp: Vec<usize> = (0..6).collect();
    let mut tree = CoreTree::from_leaves(&comp, &core_elems, &core_legs);
    tree.root = contract_subset_exact_or_greedy(&mut tree, &comp, &leg_dim);
    tree.recompute_stats();
    assert_eq!(tree.peak, 9);
    assert_eq!(tree.nodes[tree.root].elems, 1);

    let metas: Vec<TensorMeta> = core_legs
        .iter()
        .map(|legs| TensorMeta {
            shape: smallvec::smallvec![3, 3],
            legs: legs.iter().copied().collect(),
        })
        .collect();
    let greedy = super::plan::plan_pairs(metas.clone(), None, usize::MAX, usize::MAX).unwrap();
    let hc = plan_hypercut_reconf(&metas, &greedy).unwrap();
    assert_eq!(hc.peak, 9);
}
