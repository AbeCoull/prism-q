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

    // Min-Fill must not evict the HyperCut tree that reconfigures hea(50,6) fused to 2^15.
    if let std::borrow::Cow::Owned(fused6_circ) =
        crate::circuit::fusion::fuse_circuit(&hea50_6, true)
    {
        let plain6 = ScalarExpectationNetwork::for_observable(
            &hea50_6,
            &[PauliTerm::z(0), PauliTerm::z(25)],
        )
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
            plan6_fused.peak <= (1 << 15),
            "Min-Fill must not evict the 2^15 HyperCut tree on hea(50,6) fused, got {}",
            plan6_fused.peak
        );
    }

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
