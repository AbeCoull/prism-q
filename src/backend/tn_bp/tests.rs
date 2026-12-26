use std::f64::consts::{FRAC_PI_4, FRAC_PI_8};

use num_complex::Complex64;

use super::TensorNetworkBpBackend;
use crate::backend::Backend;
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::Circuit;
use crate::error::PrismError;
use crate::gates::Gate;
use crate::pauli::{PauliAxis, PauliTerm};
use crate::sim::{BackendKind, Exactness, ResolvedBackend, simulate};

const SEED: u64 = 42;

/// Build a kicked Ising circuit `prod_layer (prod_q Rx(2 * theta_h)) (prod_(u,v) Rzz(2 * j_coupling))`
/// over the given undirected edge list.
fn kicked_ising_circuit(
    num_qubits: usize,
    edges: &[(usize, usize)],
    depth: usize,
    theta_h: f64,
    j_coupling: f64,
) -> Circuit {
    let mut circuit = Circuit::new(num_qubits, 0);
    for _ in 0..depth {
        for q in 0..num_qubits {
            circuit.add_gate(Gate::Rx(2.0 * theta_h), &[q]);
        }
        for &(u, v) in edges {
            circuit.add_gate(Gate::Rzz(2.0 * j_coupling), &[u, v]);
        }
    }
    circuit
}

/// 2D square grid edges of size `rows x cols` (vertex `r * cols + c`).
fn grid_edges(rows: usize, cols: usize) -> Vec<(usize, usize)> {
    let mut edges = Vec::new();
    for r in 0..rows {
        for c in 0..cols {
            let u = r * cols + c;
            if c + 1 < cols {
                edges.push((u, u + 1));
            }
            if r + 1 < rows {
                edges.push((u, u + cols));
            }
        }
    }
    edges
}

/// Build a heavy-hex subgraph (girth 12, max degree 3) of `rows` hex rows and `cols` hex
/// columns, returning `(num_qubits, edges)`.
///
/// Each hexagon has 6 corner vertices plus 6 edge-midpoint vertices (12-cycle girth).
/// `(rows=1, cols=2)` yields 21 qubits; `(rows=4, cols=5)` yields 127+ qubits (truncated
/// to `max_qubits` by BFS if requested).
fn heavy_hex_graph(
    hex_rows: usize,
    hex_cols: usize,
    max_qubits: Option<usize>,
) -> (usize, Vec<(usize, usize)>) {
    use std::collections::{BTreeMap, VecDeque};

    // Brick-wall hex corners on integer coordinates (x, y) where horizontal bonds run
    // along x and vertical bonds alternate by (x + y) % 2.
    let mut coord_to_id: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    let mut corner_edges: Vec<(usize, usize)> = Vec::new();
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

    // Subdivide every hex edge with one midpoint qubit so every cycle has length 12.
    let mut num_qubits = coord_to_id.len();
    let mut full_edges = Vec::with_capacity(corner_edges.len() * 2);
    for (u, v) in corner_edges {
        let mid = num_qubits;
        num_qubits += 1;
        full_edges.push((u, mid));
        full_edges.push((mid, v));
    }

    let Some(cap) = max_qubits else {
        return (num_qubits, full_edges);
    };
    if num_qubits <= cap {
        return (num_qubits, full_edges);
    }

    // Extract a connected induced subgraph of `cap` qubits via BFS from vertex 0.
    let mut adj = vec![Vec::new(); num_qubits];
    for &(u, v) in &full_edges {
        adj[u].push(v);
        adj[v].push(u);
    }
    let mut remap = vec![usize::MAX; num_qubits];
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
    let mut sub_edges = Vec::new();
    for &(u, v) in &full_edges {
        if remap[u] != usize::MAX && remap[v] != usize::MAX {
            let a = remap[u].min(remap[v]);
            let b = remap[u].max(remap[v]);
            sub_edges.push((a, b));
        }
    }
    (count, sub_edges)
}

fn sv_expectations(circuit: &Circuit, observables: &[Vec<PauliTerm>]) -> Vec<f64> {
    let mut sv = StatevectorBackend::new(SEED);
    sv.init(circuit.num_qubits, circuit.num_classical_bits)
        .unwrap();
    sv.apply_instructions(&circuit.instructions).unwrap();
    sv.pauli_expectations(observables).unwrap()
}

#[test]
fn single_qubit_and_two_qubit_gates_match_statevector() {
    let mut circuit = Circuit::new(4, 0);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::Rx(0.7), &[1]);
    circuit.add_gate(Gate::Ry(-0.4), &[2]);
    circuit.add_gate(Gate::T, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.add_gate(Gate::Cz, &[1, 2]);
    circuit.add_gate(Gate::Rzz(0.6), &[2, 3]);
    circuit.add_gate(Gate::Swap, &[1, 2]);
    circuit.add_gate(Gate::S, &[3]);

    let mut bp = TensorNetworkBpBackend::new(SEED, 16);
    bp.init(4, 0).unwrap();
    bp.apply_instructions(&circuit.instructions).unwrap();

    let mut sv = StatevectorBackend::new(SEED);
    sv.init(4, 0).unwrap();
    sv.apply_instructions(&circuit.instructions).unwrap();

    let bp_probs = bp.probabilities().unwrap();
    let sv_probs = sv.probabilities().unwrap();
    for (i, (&a, &b)) in bp_probs.iter().zip(&sv_probs).enumerate() {
        assert!((a - b).abs() < 1e-12, "prob[{i}]: bp={a} vs sv={b}");
    }

    let obs: Vec<Vec<PauliTerm>> = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(1)],
        vec![PauliTerm::y(2)],
        vec![PauliTerm::z(3)],
        vec![PauliTerm::z(0), PauliTerm::z(1)],
        vec![PauliTerm::x(0), PauliTerm::z(3)],
        vec![PauliTerm::z(0), PauliTerm::y(1), PauliTerm::x(2)],
    ];
    let bp_exp = bp.pauli_expectations(&obs).unwrap();
    let sv_exp = sv.pauli_expectations(&obs).unwrap();
    for (k, (&a, &b)) in bp_exp.iter().zip(&sv_exp).enumerate() {
        assert!((a - b).abs() < 1e-12, "obs[{k}]: bp={a} vs sv={b}");
    }
    assert_eq!(bp.bp_iterations(), 1);
    assert!(bp.bp_residual() < 1e-12);
    assert_eq!(bp.exactness(), Exactness::Exact);
}

#[test]
fn tree_circuit_is_machine_exact_in_one_bp_iteration() {
    // 10-qubit binary tree.
    let edges: Vec<(usize, usize)> = (0..10)
        .flat_map(|u| {
            let mut v = Vec::new();
            if 2 * u + 1 < 10 {
                v.push((u, 2 * u + 1));
            }
            if 2 * u + 2 < 10 {
                v.push((u, 2 * u + 2));
            }
            v
        })
        .collect();
    let mut circuit = kicked_ising_circuit(10, &edges, 3, FRAC_PI_8, -FRAC_PI_4);
    for q in 0..10 {
        circuit.add_gate(Gate::Rz(0.13 * (q as f64 + 1.0)), &[q]);
    }

    let mut bp = TensorNetworkBpBackend::new(SEED, 32);
    bp.init(10, 0).unwrap();
    bp.apply_instructions(&circuit.instructions).unwrap();

    let mut obs = Vec::new();
    for q in 0..10 {
        obs.push(vec![PauliTerm::z(q)]);
        obs.push(vec![PauliTerm::x(q)]);
        obs.push(vec![PauliTerm::y(q)]);
    }
    for &(u, v) in &edges {
        obs.push(vec![PauliTerm::z(u), PauliTerm::z(v)]);
    }
    // Non-adjacent pair across the root.
    obs.push(vec![PauliTerm::z(7), PauliTerm::x(9)]);

    let bp_vals = bp.pauli_expectations(&obs).unwrap();
    let sv_vals = sv_expectations(&circuit, &obs);

    let max_err = bp_vals
        .iter()
        .zip(&sv_vals)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(max_err < 1e-12, "tree max error {max_err:.3e}");
    assert_eq!(bp.bp_iterations(), 1);
    assert!(bp.bp_residual() < 1e-12);
    assert!(bp.total_discarded() <= 1e-24);
    assert_eq!(bp.exactness(), Exactness::Exact);
}

#[test]
fn grid_4x4_d3_plaquette_readout_eliminates_four_cycle_error() {
    let edges = grid_edges(4, 4);
    let circuit = kicked_ising_circuit(16, &edges, 3, FRAC_PI_8, -FRAC_PI_4);

    let mut bp = TensorNetworkBpBackend::new(SEED, 8);
    bp.init(16, 0).unwrap();
    bp.apply_instructions(&circuit.instructions).unwrap();

    let z_obs: Vec<Vec<PauliTerm>> = (0..16).map(|q| vec![PauliTerm::z(q)]).collect();
    let zz_obs: Vec<Vec<PauliTerm>> = edges
        .iter()
        .map(|&(u, v)| vec![PauliTerm::z(u), PauliTerm::z(v)])
        .collect();

    let sv_z = sv_expectations(&circuit, &z_obs);
    let sv_zz = sv_expectations(&circuit, &zz_obs);

    // Raw BP without 2x2 plaquette correction carries ~2e-2 loop readout error at d=3.
    bp.set_plaquette_readout(false);
    let raw_z = bp.pauli_expectations(&z_obs).unwrap();
    let raw_max_err = raw_z
        .iter()
        .zip(&sv_z)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        raw_max_err > 1e-3,
        "expected raw BP loop error > 1e-3 on 4x4 d=3, got {raw_max_err:.3e}"
    );

    // 2x2 plaquette 1-loop readout closes all d=3 single-site 4-cycles to machine precision.
    bp.set_plaquette_readout(true);
    let loop_z = bp.pauli_expectations(&z_obs).unwrap();
    let loop_zz = bp.pauli_expectations(&zz_obs).unwrap();
    let z_err = loop_z
        .iter()
        .zip(&sv_z)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    let zz_err = loop_zz
        .iter()
        .zip(&sv_zz)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        z_err < 1e-10,
        "4x4 d=3 1-loop <Z> max error {z_err:.3e} (raw {raw_max_err:.3e})"
    );
    // Two-site <ZZ> at d=3 reaches length-6 (2x3) loops on a 4x4 grid, leaving ~1.5e-2;
    // on a single 2x2 plaquette (below) both <Z> and <ZZ> are exact.
    assert!(zz_err < 2e-2, "4x4 d=3 1-loop <ZZ> max error {zz_err:.3e}");
    assert!(bp.bp_residual() < 1e-9);
    assert!(bp.max_plaquette_loop_weight() < 1e-10);

    // On a single 2x2 plaquette (4q, depth 4), 1-loop readout is exact for both <Z> and <ZZ>.
    let p_edges = grid_edges(2, 2);
    let p_circ = kicked_ising_circuit(4, &p_edges, 4, FRAC_PI_8, -FRAC_PI_4);
    let mut bp2 = TensorNetworkBpBackend::new(SEED, 16);
    bp2.init(4, 0).unwrap();
    bp2.apply_instructions(&p_circ.instructions).unwrap();
    let p_obs: Vec<Vec<PauliTerm>> = (0..4)
        .map(|q| vec![PauliTerm::z(q)])
        .chain(
            p_edges
                .iter()
                .map(|&(u, v)| vec![PauliTerm::z(u), PauliTerm::z(v)]),
        )
        .collect();
    let bp2_vals = bp2.pauli_expectations(&p_obs).unwrap();
    let sv2_vals = sv_expectations(&p_circ, &p_obs);
    for (k, (&a, &b)) in bp2_vals.iter().zip(&sv2_vals).enumerate() {
        assert!(
            (a - b).abs() < 1e-11,
            "2x2 plaquette obs[{k}]: bp={a} vs sv={b}"
        );
    }
}

#[test]
fn heavy_hex_16q_d5_chi16_matches_statevector_tightly() {
    let (n, edges) = heavy_hex_graph(1, 2, Some(16));
    assert_eq!(n, 16);
    let circuit = kicked_ising_circuit(n, &edges, 5, FRAC_PI_8, -FRAC_PI_4);

    let mut bp = TensorNetworkBpBackend::new(SEED, 16);
    bp.init(n, 0).unwrap();
    bp.apply_instructions(&circuit.instructions).unwrap();

    let z_obs: Vec<Vec<PauliTerm>> = (0..n).map(|q| vec![PauliTerm::z(q)]).collect();
    let zz_obs: Vec<Vec<PauliTerm>> = edges
        .iter()
        .map(|&(u, v)| vec![PauliTerm::z(u), PauliTerm::z(v)])
        .collect();

    let bp_z = bp.pauli_expectations(&z_obs).unwrap();
    let bp_zz = bp.pauli_expectations(&zz_obs).unwrap();
    let sv_z = sv_expectations(&circuit, &z_obs);
    let sv_zz = sv_expectations(&circuit, &zz_obs);

    let max_dz = bp_z
        .iter()
        .zip(&sv_z)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    let max_dzz = bp_zz
        .iter()
        .zip(&sv_zz)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(max_dz < 5e-4, "16q heavy-hex max|dZ| = {max_dz:.3e}");
    assert!(max_dzz < 5e-4, "16q heavy-hex max|dZZ| = {max_dzz:.3e}");
    assert!(bp.bp_residual() < 1e-8);
}

#[test]
fn heavy_hex_127q_scaling_smoke_test() {
    let (n, edges) = heavy_hex_graph(5, 5, Some(127));
    assert_eq!(n, 127);
    let circuit = kicked_ising_circuit(n, &edges, 2, FRAC_PI_8, -FRAC_PI_4);

    let mut bp = TensorNetworkBpBackend::new(SEED, 4);
    bp.init(n, 0).unwrap();
    bp.apply_instructions(&circuit.instructions).unwrap();

    assert_eq!(bp.num_edges(), edges.len());
    assert!(bp.bp_residual() < 1e-8);
    assert!(bp.current_max_bond_dim() <= 4);

    let z_obs: Vec<Vec<PauliTerm>> = (0..n).map(|q| vec![PauliTerm::z(q)]).collect();
    let vals = bp.pauli_expectations(&z_obs).unwrap();
    assert_eq!(vals.len(), n);
    for (q, &v) in vals.iter().enumerate() {
        assert!(v.is_finite() && (-1.0..=1.0).contains(&v), "q[{q}] = {v}");
    }

    // Native sampling works at 127 qubits with no dense buffer.
    let shots = bp.sample_basis_states(16, SEED).unwrap();
    assert_eq!(shots.num_shots(), 16);

    // Dense export past 16 qubits returns BackendUnsupported cleanly.
    assert!(matches!(
        bp.export_statevector(),
        Err(PrismError::BackendUnsupported { .. })
    ));
    assert!(matches!(
        bp.probabilities(),
        Err(PrismError::BackendUnsupported { .. })
    ));
}

#[test]
fn measurements_resets_conditionals_and_native_sampling_work() {
    // Bell pair measurement correlation: measuring q0 collapses q1 identically.
    let mut bell = Circuit::new(2, 2);
    bell.add_gate(Gate::H, &[0]);
    bell.add_gate(Gate::Cx, &[0, 1]);
    bell.add_measure(0, 0);
    bell.add_measure(1, 1);

    for seed in 0..16 {
        let mut bp = TensorNetworkBpBackend::new(seed, 8);
        bp.init(2, 2).unwrap();
        bp.apply_instructions(&bell.instructions).unwrap();
        let bits = bp.classical_results();
        assert_eq!(bits[0], bits[1], "Bell correlation broken on seed {seed}");
    }

    // Native sampling reproduces GHZ statistics accurately on a 5-qubit tree.
    let mut ghz = Circuit::new(5, 5);
    ghz.add_gate(Gate::H, &[0]);
    for q in 0..4 {
        ghz.add_gate(Gate::Cx, &[q, q + 1]);
    }
    ghz.measure_all();
    let res = simulate(&ghz)
        .backend(BackendKind::TensorNetworkBp { max_bond_dim: 8 })
        .seed(SEED)
        .shots(200)
        .unwrap();
    assert_eq!(res.metadata.backend, ResolvedBackend::TensorNetworkBp);
    for shot in &res.shots {
        assert!(
            shot.iter().all(|&b| b) || shot.iter().all(|&b| !b),
            "GHZ sample not all-0 or all-1: {shot:?}"
        );
    }

    // Reset collapses and restores |0>.
    let mut reset_circ = Circuit::new(2, 1);
    reset_circ.add_gate(Gate::X, &[0]);
    reset_circ.add_reset(0);
    reset_circ.add_measure(0, 0);
    let outcome = simulate(&reset_circ)
        .backend(BackendKind::TensorNetworkBp { max_bond_dim: 4 })
        .seed(SEED)
        .run()
        .unwrap();
    assert!(!outcome.classical_bits[0]);
}

#[test]
fn toffoli_decomposition_and_error_paths() {
    // 3-qubit Toffoli decomposes via 2-qubit gates and matches statevector.
    let mut ccx = Circuit::new(3, 0);
    ccx.add_gate(Gate::H, &[0]);
    ccx.add_gate(Gate::Ry(0.8), &[1]);
    ccx.add_gate(Gate::mcu(Gate::X.matrix_2x2(), 2), &[0, 1, 2]);
    let mut bp = TensorNetworkBpBackend::new(SEED, 8);
    bp.init(3, 0).unwrap();
    bp.apply_instructions(&ccx.instructions).unwrap();
    let mut sv = StatevectorBackend::new(SEED);
    sv.init(3, 0).unwrap();
    sv.apply_instructions(&ccx.instructions).unwrap();
    for (&a, b) in bp
        .probabilities()
        .unwrap()
        .iter()
        .zip(sv.probabilities().unwrap())
    {
        assert!((a - b).abs() < 1e-11, "ccx prob {a} vs {b}");
    }

    // Dense 3q unitary (3-qubit QFT matrix, non-diagonal and non-MCU) returns BackendUnsupported cleanly.
    let mut qft8 = vec![Complex64::new(0.0, 0.0); 64];
    let inv_sqrt8 = 1.0 / (8.0f64).sqrt();
    for r in 0..8 {
        for c in 0..8 {
            let angle = std::f64::consts::TAU * ((r * c) as f64) / 8.0;
            qft8[r * 8 + c] = Complex64::from_polar(inv_sqrt8, angle);
        }
    }
    let gate_u3 = Gate::unitary(qft8, 3).unwrap();
    assert!(matches!(gate_u3, Gate::Unitary(_)));
    let mut bad_u = Circuit::new(3, 0);
    bad_u.add_gate(gate_u3, &[0, 1, 2]);
    let mut bp = TensorNetworkBpBackend::new(SEED, 8);
    bp.init(3, 0).unwrap();
    assert!(matches!(
        bp.apply_instructions(&bad_u.instructions),
        Err(PrismError::BackendUnsupported { .. })
    ));

    // 4-qubit MCU returns BackendUnsupported cleanly.
    let mut bad_mcu = Circuit::new(4, 0);
    bad_mcu.add_gate(Gate::mcu(Gate::X.matrix_2x2(), 3), &[0, 1, 2, 3]);
    let mut bp = TensorNetworkBpBackend::new(SEED, 8);
    bp.init(4, 0).unwrap();
    assert!(matches!(
        bp.apply_instructions(&bad_mcu.instructions),
        Err(PrismError::BackendUnsupported { .. })
    ));

    // Zero max_bond_dim rejected by simulate validation.
    let c = Circuit::new(2, 0);
    assert!(matches!(
        simulate(&c)
            .backend(BackendKind::TensorNetworkBp { max_bond_dim: 0 })
            .seed(SEED)
            .run(),
        Err(PrismError::InvalidParameter { .. })
    ));
}

#[test]
fn simulate_expectation_marginals_rdm_and_auto_never_selects_tn_bp() {
    let mut circuit = Circuit::new(4, 0);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.add_gate(Gate::Ry(0.5), &[2]);
    circuit.add_gate(Gate::Cz, &[1, 2]);
    circuit.add_gate(Gate::Rx(0.3), &[3]);
    circuit.add_gate(Gate::Cx, &[2, 3]);

    let obs = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(1), PauliTerm::z(2)],
        vec![PauliTerm::new(0, PauliAxis::Y), PauliTerm::z(3)],
    ];
    let bp_res = simulate(&circuit)
        .backend(BackendKind::TensorNetworkBp { max_bond_dim: 16 })
        .seed(SEED)
        .expectation_values_reported(&obs)
        .unwrap();
    let sv_res = simulate(&circuit)
        .backend(BackendKind::Statevector)
        .seed(SEED)
        .expectation_values_reported(&obs)
        .unwrap();
    assert_eq!(bp_res.metadata.backend, ResolvedBackend::TensorNetworkBp);
    for (&a, &b) in bp_res.values.iter().zip(&sv_res.values) {
        assert!((a - b).abs() < 1e-11, "exp {a} vs {b}");
    }

    let bp_marg = simulate(&circuit)
        .backend(BackendKind::TensorNetworkBp { max_bond_dim: 16 })
        .seed(SEED)
        .marginals()
        .unwrap();
    let sv_marg = simulate(&circuit)
        .backend(BackendKind::Statevector)
        .seed(SEED)
        .marginals()
        .unwrap();
    for ((a0, a1), (b0, b1)) in bp_marg.marginals.iter().zip(&sv_marg.marginals) {
        assert!((a0 - b0).abs() < 1e-11 && (a1 - b1).abs() < 1e-11);
    }

    let bp_rdm = simulate(&circuit)
        .backend(BackendKind::TensorNetworkBp { max_bond_dim: 16 })
        .seed(SEED)
        .reduced_density_matrix(&[1, 2])
        .unwrap();
    let sv_rdm = simulate(&circuit)
        .backend(BackendKind::Statevector)
        .seed(SEED)
        .reduced_density_matrix(&[1, 2])
        .unwrap();
    for (a, b) in bp_rdm.data.iter().zip(&sv_rdm.data) {
        assert!((a - b).norm() < 1e-11, "rdm {a} vs {b}");
    }

    // Auto dispatch never selects TensorNetworkBp (including on Clifford circuits).
    let mut cliff = Circuit::new(6, 0);
    cliff.add_gate(Gate::H, &[0]);
    for q in 0..5 {
        cliff.add_gate(Gate::Cx, &[q, q + 1]);
    }
    let auto_out = simulate(&cliff).seed(SEED).run().unwrap();
    assert_ne!(auto_out.metadata.backend, ResolvedBackend::TensorNetworkBp);
}

#[test]
fn born_sampling_branching_tree_matches_statevector() {
    // 3-qubit branching tree 1 -- 0 -- 2 where collapsing the root q0 leaves
    // q1 and q2 correlated through the already-measured vertex q0.
    let mut ghz_x0 = Circuit::new(3, 0);
    ghz_x0.add_gate(Gate::H, &[0]);
    ghz_x0.add_gate(Gate::Cx, &[0, 1]);
    ghz_x0.add_gate(Gate::Cx, &[0, 2]);
    ghz_x0.add_gate(Gate::H, &[0]);

    let mut bp_ghz = TensorNetworkBpBackend::new(SEED, 8);
    bp_ghz.init(3, 0).unwrap();
    bp_ghz.apply_instructions(&ghz_x0.instructions).unwrap();
    let shots_ghz = bp_ghz.sample_basis_states(4_000, SEED).unwrap();
    let mut hist_ghz = [0usize; 8];
    for &word in shots_ghz.words() {
        hist_ghz[word as usize] += 1;
    }
    let mut sv_ghz = StatevectorBackend::new(SEED);
    sv_ghz.init(3, 0).unwrap();
    sv_ghz.apply_instructions(&ghz_x0.instructions).unwrap();
    let sv_probs_ghz = sv_ghz.probabilities().unwrap();
    for (outcome, (&count, &exact)) in hist_ghz.iter().zip(&sv_probs_ghz).enumerate() {
        if exact < 1e-12 {
            assert_eq!(
                count, 0,
                "forbidden branching-tree outcome {outcome:03b} appeared {count} times"
            );
        } else {
            let emp = count as f64 / shots_ghz.num_shots() as f64;
            assert!(
                (emp - exact).abs() < 0.025,
                "outcome {outcome:03b}: empirical {emp:.4} vs exact {exact:.4}"
            );
        }
    }

    // Non-Clifford branching tree 1 -- 0 -- 2 with asymmetric rotations on all three sites.
    let mut tree = Circuit::new(3, 0);
    tree.add_gate(Gate::Ry(0.9), &[0]);
    tree.add_gate(Gate::Ry(0.4), &[1]);
    tree.add_gate(Gate::Ry(-0.5), &[2]);
    tree.add_gate(Gate::Cx, &[0, 1]);
    tree.add_gate(Gate::Cx, &[0, 2]);
    tree.add_gate(Gate::Rx(1.1), &[0]);
    tree.add_gate(Gate::Rzz(0.7), &[0, 1]);
    tree.add_gate(Gate::Rzz(-0.8), &[0, 2]);
    tree.add_gate(Gate::Ry(0.8), &[0]);
    tree.add_gate(Gate::Rx(0.6), &[1]);
    tree.add_gate(Gate::Ry(-0.7), &[2]);

    let mut bp = TensorNetworkBpBackend::new(SEED, 16);
    bp.init(3, 0).unwrap();
    bp.apply_instructions(&tree.instructions).unwrap();
    let num_shots = 20_000;
    let shots = bp.sample_basis_states(num_shots, SEED).unwrap();
    let mut hist = [0usize; 8];
    for &word in shots.words() {
        hist[word as usize] += 1;
    }

    let mut sv = StatevectorBackend::new(SEED);
    sv.init(3, 0).unwrap();
    sv.apply_instructions(&tree.instructions).unwrap();
    let sv_probs = sv.probabilities().unwrap();

    let mut tvd = 0.0f64;
    for (outcome, (&count, &exact)) in hist.iter().zip(&sv_probs).enumerate() {
        let emp = count as f64 / num_shots as f64;
        tvd += 0.5 * (emp - exact).abs();
        assert!(
            (emp - exact).abs() < 0.015,
            "branching tree outcome {outcome:03b}: empirical {emp:.4} vs exact {exact:.4}"
        );
    }
    assert!(tvd < 0.02, "branching tree TVD {tvd:.4}");
}

#[test]
fn born_sampling_four_cycle_matches_statevector() {
    // 4-qubit cycle 0 -- 1 -- 2 -- 3 -- 0: once q0 collapses in the Z basis, the
    // remaining graph forms a path 1 -- 2 -- 3, and BP re-convergence propagates
    // every measurement around the cycle through already-measured vertices.
    let mut cycle = Circuit::new(4, 0);
    for q in 0..4 {
        cycle.add_gate(Gate::H, &[q]);
    }
    for &(u, v) in &[(0, 1), (1, 2), (2, 3), (3, 0)] {
        cycle.add_gate(Gate::Cz, &[u, v]);
    }
    cycle.add_gate(Gate::Ry(0.9), &[1]);
    cycle.add_gate(Gate::Rx(0.7), &[2]);
    cycle.add_gate(Gate::Ry(-0.8), &[3]);

    let mut bp = TensorNetworkBpBackend::new(SEED, 16);
    bp.init(4, 0).unwrap();
    bp.apply_instructions(&cycle.instructions).unwrap();
    let num_shots = 20_000;
    let shots = bp.sample_basis_states(num_shots, SEED).unwrap();
    let mut hist = [0usize; 16];
    for &word in shots.words() {
        hist[word as usize] += 1;
    }

    let mut sv = StatevectorBackend::new(SEED);
    sv.init(4, 0).unwrap();
    sv.apply_instructions(&cycle.instructions).unwrap();
    let sv_probs = sv.probabilities().unwrap();

    let mut tvd = 0.0f64;
    for (outcome, (&count, &exact)) in hist.iter().zip(&sv_probs).enumerate() {
        let emp = count as f64 / num_shots as f64;
        tvd += 0.5 * (emp - exact).abs();
        assert!(
            (emp - exact).abs() < 0.015,
            "4-cycle outcome {outcome:04b}: empirical {emp:.4} vs exact {exact:.4}"
        );
    }
    assert!(tvd < 0.025, "4-cycle TVD {tvd:.4}");
}

#[test]
fn edge_colored_heavy_hex_and_staircase_avoid_quadratic_bp_sweeps() {
    // 127q heavy-hex kicked Ising at depth 4, chi=4 enters the truncation regime; edge
    // coloring groups each 144-edge Rzz layer into 3-4 disjoint matching layers rather
    // than triggering ~72 global sweeps per layer.
    let (n, edges) = heavy_hex_graph(5, 5, Some(127));
    assert_eq!(n, 127);
    let hh_circ = kicked_ising_circuit(n, &edges, 4, FRAC_PI_8, -FRAC_PI_4);
    let mut bp_hh = TensorNetworkBpBackend::new(SEED, 4);
    bp_hh.init(n, 0).unwrap();
    bp_hh.apply_instructions(&hh_circ.instructions).unwrap();
    assert!(
        bp_hh.global_bp_sweeps <= 20,
        "expected O(depth * colors) global BP sweeps on 127q heavy-hex, got {}",
        bp_hh.global_bp_sweeps
    );
    assert!(bp_hh.bp_residual() < 1e-8);

    // 40q non-commuting Cx staircase at depth 3, chi=4 uses bounded local refreshes
    // between periodic global sweeps instead of sweeping globally on every overlapping Cx.
    let mut stair40 = Circuit::new(40, 0);
    for layer in 0..3 {
        for q in 0..40 {
            stair40.add_gate(Gate::Ry(0.35 + 0.07 * ((q + layer) % 7) as f64), &[q]);
        }
        for q in 0..39 {
            stair40.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    let mut bp_stair = TensorNetworkBpBackend::new(SEED, 4);
    bp_stair.init(40, 0).unwrap();
    bp_stair.apply_instructions(&stair40.instructions).unwrap();
    assert!(
        bp_stair.global_bp_sweeps <= 20,
        "expected O(depth) global BP sweeps on 40q Cx staircase, got {}",
        bp_stair.global_bp_sweeps
    );
    assert!(bp_stair.bp_residual() < 1e-12);

    // Non-commuting 10q circuit with overlapping Cx, Swap, and Ry preserves exact gate
    // ordering under DAG layering and matches StatevectorBackend to machine precision.
    let mut non_comm = Circuit::new(10, 0);
    for layer in 0..3 {
        for q in 0..10 {
            non_comm.add_gate(Gate::Ry(0.3 + 0.11 * ((q + layer) % 5) as f64), &[q]);
            non_comm.add_gate(Gate::Rz(-0.2 + 0.09 * q as f64), &[q]);
        }
        for q in 0..9 {
            if (q + layer) % 3 == 0 {
                non_comm.add_gate(Gate::Swap, &[q, q + 1]);
            } else {
                non_comm.add_gate(Gate::Cx, &[q, q + 1]);
            }
        }
    }
    let mut bp_nc = TensorNetworkBpBackend::new(SEED, 32);
    bp_nc.init(10, 0).unwrap();
    bp_nc.apply_instructions(&non_comm.instructions).unwrap();

    let mut sv_nc = StatevectorBackend::new(SEED);
    sv_nc.init(10, 0).unwrap();
    sv_nc.apply_instructions(&non_comm.instructions).unwrap();

    let bp_probs = bp_nc.probabilities().unwrap();
    let sv_probs = sv_nc.probabilities().unwrap();
    let max_dp = bp_probs
        .iter()
        .zip(&sv_probs)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_dp < 1e-11,
        "non-commuting DAG-layered max prob error {max_dp:.3e}"
    );
}

#[test]
fn vertex_colored_bp_is_bitwise_deterministic_across_thread_counts() {
    // Test both bipartite heavy-hex (2-colored) and a non-bipartite graph with triangles
    // (greedy 3+ colored) above MIN_PAR_BP_SITES.
    let (n_hh, edges_hh) = heavy_hex_graph(1, 2, Some(21));
    let circ_hh = kicked_ising_circuit(n_hh, &edges_hh, 4, FRAC_PI_8, -FRAC_PI_4);
    let obs_hh: Vec<Vec<PauliTerm>> = (0..n_hh).map(|q| vec![PauliTerm::z(q)]).collect();

    // Non-bipartite 18-qubit ring with triangle chords (odd cycles force greedy coloring).
    let mut tri_edges = Vec::new();
    for q in 0..18 {
        tri_edges.push((q, (q + 1) % 18));
        if q % 3 == 0 {
            tri_edges.push((q, (q + 2) % 18));
        }
    }
    let circ_tri = kicked_ising_circuit(18, &tri_edges, 3, FRAC_PI_8, -FRAC_PI_4);
    let obs_tri: Vec<Vec<PauliTerm>> = (0..18).map(|q| vec![PauliTerm::z(q)]).collect();

    for (label, circ, obs, chi) in [
        ("heavy_hex_21q", &circ_hh, &obs_hh, 8usize),
        ("non_bipartite_18q", &circ_tri, &obs_tri, 8usize),
    ] {
        let run_once = || {
            let mut bp = TensorNetworkBpBackend::new(SEED, chi);
            bp.init(circ.num_qubits, 0).unwrap();
            bp.apply_instructions(&circ.instructions).unwrap();
            let vals = bp.pauli_expectations(obs).unwrap();
            (vals, bp.bp_residual(), bp.bp_iterations())
        };

        #[cfg(feature = "parallel")]
        {
            let serial_res = crate::backend::with_serial_kernels(run_once);
            let pool1 = rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .unwrap();
            let pool4 = rayon::ThreadPoolBuilder::new()
                .num_threads(4)
                .build()
                .unwrap();
            let par1_res = pool1.install(run_once);
            let par4_res = pool4.install(run_once);

            assert_eq!(
                serial_res.2, par1_res.2,
                "{label}: iterations serial vs 1-thread"
            );
            assert_eq!(
                par1_res.2, par4_res.2,
                "{label}: iterations 1-thread vs 4-thread"
            );
            assert_eq!(
                serial_res.1.to_bits(),
                par4_res.1.to_bits(),
                "{label}: residual bitwise mismatch"
            );
            for (k, ((&a, &b), &c)) in serial_res
                .0
                .iter()
                .zip(&par1_res.0)
                .zip(&par4_res.0)
                .enumerate()
            {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{label}: obs[{k}] serial vs 1-thread mismatch"
                );
                assert_eq!(
                    b.to_bits(),
                    c.to_bits(),
                    "{label}: obs[{k}] 1-thread vs 4-thread mismatch"
                );
            }
        }
        #[cfg(not(feature = "parallel"))]
        {
            let r1 = run_once();
            let r2 = run_once();
            assert_eq!(r1.0.len(), r2.0.len(), "{label}: len mismatch");
            assert_eq!(r1.1.to_bits(), r2.1.to_bits(), "{label}: residual mismatch");
            assert_eq!(r1.2, r2.2, "{label}: iterations mismatch");
            for (k, (a, b)) in r1.0.iter().zip(&r2.0).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "{label}: obs[{k}] mismatch");
            }
        }
    }
}

#[test]
fn reseed_for_shot_matches_fresh_backend_deterministically() {
    use crate::backend::sealed::Sealed;

    let mut circ = Circuit::new(4, 4);
    circ.add_gate(Gate::H, &[0]);
    circ.add_gate(Gate::Ry(0.7), &[1]);
    circ.add_gate(Gate::Cx, &[0, 1]);
    circ.add_gate(Gate::Cx, &[1, 2]);
    circ.add_measure(1, 1);
    circ.add_reset(1);
    circ.add_gate(Gate::H, &[1]);
    circ.add_gate(Gate::Cz, &[1, 3]);
    circ.add_gate(Gate::Rx(0.5), &[2]);
    circ.add_measure(0, 0);
    circ.add_measure(2, 2);
    circ.add_measure(3, 3);

    let obs: Vec<Vec<PauliTerm>> = (0..4).map(|q| vec![PauliTerm::z(q)]).collect();
    let mut reused = TensorNetworkBpBackend::new(0, 8);

    for shot_seed in 100u64..116 {
        assert!(reused.reseed_for_shot(shot_seed));
        reused.init(4, 4).unwrap();
        reused.apply_instructions(&circ.instructions).unwrap();

        let mut fresh = TensorNetworkBpBackend::new(shot_seed, 8);
        fresh.init(4, 4).unwrap();
        fresh.apply_instructions(&circ.instructions).unwrap();

        assert_eq!(
            reused.classical_results(),
            fresh.classical_results(),
            "classical bits differed on seed {shot_seed}"
        );
        let r_exp = reused.pauli_expectations(&obs).unwrap();
        let f_exp = fresh.pauli_expectations(&obs).unwrap();
        for (q, (&a, &b)) in r_exp.iter().zip(&f_exp).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "seed {shot_seed} qubit {q}: reused={a} vs fresh={b}"
            );
        }
    }
}

#[test]
fn deduplicated_and_grouped_pauli_expectations_match_single_and_statevector() {
    // 8-qubit tree with two disconnected components: {0,1,2,3,4} and {5,6,7}.
    let edges = [(0, 1), (1, 2), (1, 3), (3, 4), (5, 6), (6, 7)];
    let mut circ = kicked_ising_circuit(8, &edges, 3, FRAC_PI_8, -FRAC_PI_4);
    for q in 0..8 {
        circ.add_gate(Gate::Ry(0.19 * (q as f64 + 1.0)), &[q]);
        circ.add_gate(Gate::Rz(-0.13 * (q as f64 + 1.0)), &[q]);
    }

    let mut bp = TensorNetworkBpBackend::new(SEED, 32);
    bp.init(8, 0).unwrap();
    bp.apply_instructions(&circ.instructions).unwrap();

    let axes = [PauliAxis::X, PauliAxis::Y, PauliAxis::Z];
    let mut obs: Vec<Vec<PauliTerm>> = vec![Vec::new()];
    // All 1q Paulis (with duplicates).
    for q in 0..8 {
        for &ax in &axes {
            obs.push(vec![PauliTerm::new(q, ax)]);
        }
    }
    obs.push(vec![PauliTerm::z(1)]);
    // All 9 adjacent 2q Paulis on edge (1, 3) plus reversed duplicates.
    for &a in &axes {
        for &b in &axes {
            obs.push(vec![PauliTerm::new(1, a), PauliTerm::new(3, b)]);
        }
    }
    obs.push(vec![
        PauliTerm::new(3, PauliAxis::Y),
        PauliTerm::new(1, PauliAxis::X),
    ]);
    // Shared-support 3q and 4q strings across connected and disconnected components.
    for &a in &axes {
        for &b in &axes {
            obs.push(vec![
                PauliTerm::new(0, a),
                PauliTerm::new(2, b),
                PauliTerm::new(4, PauliAxis::Z),
            ]);
            obs.push(vec![
                PauliTerm::new(0, a),
                PauliTerm::new(4, b),
                PauliTerm::new(5, PauliAxis::X),
                PauliTerm::new(7, PauliAxis::Z),
            ]);
        }
    }
    // Reversed-order duplicate of a 3q observable.
    obs.push(vec![
        PauliTerm::new(4, PauliAxis::Z),
        PauliTerm::new(2, PauliAxis::Y),
        PauliTerm::new(0, PauliAxis::X),
    ]);

    let batch_vals = bp.pauli_expectations(&obs).unwrap();
    let sv_vals = sv_expectations(&circ, &obs);

    for (k, (&got, &exact)) in batch_vals.iter().zip(&sv_vals).enumerate() {
        assert!(
            (got - exact).abs() < 1e-11,
            "tree grouped obs[{k}] ({:?}): bp={got} vs sv={exact}",
            obs[k]
        );
    }
    // Check single-observable evaluation matches the deduplicated batch.
    for (k, o) in obs.iter().enumerate().step_by(5) {
        let single = bp.pauli_expectations(std::slice::from_ref(o)).unwrap()[0];
        assert!(
            (batch_vals[k] - single).abs() < 1e-13,
            "obs[{k}] batch={:.16} vs single={:.16}",
            batch_vals[k],
            single
        );
    }
}

#[test]
fn rdm_k3_and_k4_past_16_qubits_match_mps_and_exact_states() {
    use crate::backend::mps::MpsBackend;

    // 1. 20-qubit GHZ state: analytical 3-qubit RDM is 0.5 (|000><000| + |111><111|).
    let mut ghz = Circuit::new(20, 0);
    ghz.add_gate(Gate::H, &[0]);
    for q in 0..19 {
        ghz.add_gate(Gate::Cx, &[q, q + 1]);
    }
    let mut bp_ghz = TensorNetworkBpBackend::new(SEED, 8);
    bp_ghz.init(20, 0).unwrap();
    bp_ghz.apply_instructions(&ghz.instructions).unwrap();

    let rho_ghz = bp_ghz.reduced_density_matrix(&[2, 10, 19]).unwrap();
    assert_eq!(rho_ghz.len(), 64);
    for r in 0..8 {
        for c in 0..8 {
            let expected = if (r == 0 && c == 0) || (r == 7 && c == 7) {
                Complex64::new(0.5, 0.0)
            } else {
                Complex64::new(0.0, 0.0)
            };
            assert!(
                (rho_ghz[r * 8 + c] - expected).norm() < 1e-11,
                "20q GHZ 3q RDM [{r},{c}]: got {:?}, expected {:?}",
                rho_ghz[r * 8 + c],
                expected
            );
        }
    }

    // 2. 20-qubit non-Clifford chain compared directly against MpsBackend for k=3 and k=4.
    let chain_edges: Vec<(usize, usize)> = (0..19).map(|q| (q, q + 1)).collect();
    let mut chain = kicked_ising_circuit(20, &chain_edges, 3, FRAC_PI_8, -FRAC_PI_4);
    for q in 0..20 {
        chain.add_gate(Gate::Rz(0.11 * (q as f64 + 1.0)), &[q]);
    }
    let mut bp = TensorNetworkBpBackend::new(SEED, 32);
    bp.init(20, 0).unwrap();
    bp.apply_instructions(&chain.instructions).unwrap();

    let mut mps = MpsBackend::new(SEED, 32);
    mps.init(20, 0).unwrap();
    mps.apply_instructions(&chain.instructions).unwrap();

    for subsystem in [vec![8, 9, 10], vec![2, 10, 17], vec![1, 6, 13, 18]] {
        let bp_rho = bp.reduced_density_matrix(&subsystem).unwrap();
        let mps_rho = mps.reduced_density_matrix(&subsystem).unwrap();
        let max_err = bp_rho
            .iter()
            .zip(&mps_rho)
            .map(|(a, b)| (a - b).norm())
            .fold(0.0f64, f64::max);
        assert!(
            max_err < 1e-10,
            "20q chain RDM on {subsystem:?}: max error {max_err:.3e}"
        );
    }

    // k = 7 past 16 qubits declines cleanly.
    assert!(matches!(
        bp.reduced_density_matrix(&[0, 1, 2, 3, 4, 5, 6]),
        Err(PrismError::BackendUnsupported { .. })
    ));
}

#[test]
fn schmidt_values_and_overlap_sq_match_statevector_and_scale_past_16q() {
    use crate::backend::mps::MpsBackend;

    // 1. Small 8-qubit branching tree: exact Schmidt values and overlap_sq vs StatevectorBackend.
    let edges_a = [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6), (5, 7)];
    let mut circ_a = kicked_ising_circuit(8, &edges_a, 3, FRAC_PI_8, -FRAC_PI_4);
    for q in 0..8 {
        circ_a.add_gate(Gate::Ry(0.21 * (q as f64 + 1.0)), &[q]);
        circ_a.add_gate(Gate::Rz(0.17 * (q as f64 + 1.0)), &[q]);
    }

    let mut circ_b = circ_a.clone();
    circ_b.add_gate(Gate::Rx(0.45), &[3]);
    circ_b.add_gate(Gate::Rzz(0.3), &[2, 5]);

    // Different tree subset (chain on {0..4}, product on {5..7}): union with edges_a is still acyclic!
    let mut circ_sub = Circuit::new(8, 0);
    for q in 0..8 {
        circ_sub.add_gate(Gate::Ry(0.3 * (q as f64 + 1.0)), &[q]);
    }
    circ_sub.add_gate(Gate::Cx, &[0, 1]);
    circ_sub.add_gate(Gate::Cz, &[1, 3]);

    let mut ghz_plus = Circuit::new(8, 0);
    ghz_plus.add_gate(Gate::H, &[0]);
    for &(u, v) in &edges_a {
        ghz_plus.add_gate(Gate::Cx, &[u, v]);
    }
    let mut ghz_minus = ghz_plus.clone();
    ghz_minus.add_gate(Gate::Z, &[7]);

    let mut bp_a = TensorNetworkBpBackend::new(SEED, 32);
    bp_a.init(8, 0).unwrap();
    bp_a.apply_instructions(&circ_a.instructions).unwrap();
    let mut bp_b = TensorNetworkBpBackend::new(SEED, 32);
    bp_b.init(8, 0).unwrap();
    bp_b.apply_instructions(&circ_b.instructions).unwrap();
    let mut bp_sub = TensorNetworkBpBackend::new(SEED, 32);
    bp_sub.init(8, 0).unwrap();
    bp_sub.apply_instructions(&circ_sub.instructions).unwrap();
    let mut bp_gp = TensorNetworkBpBackend::new(SEED, 8);
    bp_gp.init(8, 0).unwrap();
    bp_gp.apply_instructions(&ghz_plus.instructions).unwrap();
    let mut bp_gm = TensorNetworkBpBackend::new(SEED, 8);
    bp_gm.init(8, 0).unwrap();
    bp_gm.apply_instructions(&ghz_minus.instructions).unwrap();

    let mut sv_a = StatevectorBackend::new(SEED);
    sv_a.init(8, 0).unwrap();
    sv_a.apply_instructions(&circ_a.instructions).unwrap();
    let mut sv_b = StatevectorBackend::new(SEED);
    sv_b.init(8, 0).unwrap();
    sv_b.apply_instructions(&circ_b.instructions).unwrap();
    let mut sv_sub = StatevectorBackend::new(SEED);
    sv_sub.init(8, 0).unwrap();
    sv_sub.apply_instructions(&circ_sub.instructions).unwrap();

    // Check Schmidt values across single-bridge cuts and multi-edge cuts.
    for cut in [
        vec![1, 3, 4],
        vec![2, 5, 6, 7],
        vec![5, 7],
        vec![7],
        vec![0, 3, 6],
    ] {
        let bp_s = bp_a.schmidt_values(&cut).unwrap();
        let sv_s = sv_a.schmidt_values(&cut).unwrap();
        assert_eq!(bp_s.len(), sv_s.len(), "cut {cut:?}: len mismatch");
        for (i, (&x, &y)) in bp_s.iter().zip(&sv_s).enumerate() {
            assert!(
                (x - y).abs() < 1e-11,
                "8q tree cut {cut:?} s[{i}]: bp={x} vs sv={y}"
            );
        }
    }

    // Check overlap_sq: self, perturbed, sub-graph, orthogonal, and cross-backend.
    assert!((bp_a.overlap_sq(&bp_a).unwrap() - 1.0).abs() < 1e-12);
    assert!((bp_a.overlap_sq(&bp_b).unwrap() - sv_a.overlap_sq(&sv_b).unwrap()).abs() < 1e-11);
    assert!((bp_a.overlap_sq(&bp_sub).unwrap() - sv_a.overlap_sq(&sv_sub).unwrap()).abs() < 1e-11);
    assert!(bp_gp.overlap_sq(&bp_gm).unwrap() < 1e-12);
    assert!((bp_a.overlap_sq(&sv_b).unwrap() - sv_a.overlap_sq(&sv_b).unwrap()).abs() < 1e-11);

    // 2. Wide 20-qubit polynomial schmidt_values and overlap_sq vs MpsBackend.
    // Two disconnected 10-qubit chains inside a 20-qubit register test multi-bridge Kronecker
    // product as well as single-bridge and small-side RDM cuts.
    let mut chain20 = Circuit::new(20, 0);
    for layer in 0..3 {
        for q in 0..20 {
            chain20.add_gate(Gate::Rx(0.35 + 0.05 * ((q + layer) % 5) as f64), &[q]);
            chain20.add_gate(Gate::Rz(-0.2 + 0.03 * q as f64), &[q]);
        }
        for q in 0..19 {
            if q != 9 {
                chain20.add_gate(Gate::Rzz(-0.45), &[q, q + 1]);
            }
        }
    }
    let mut chain20_b = chain20.clone();
    chain20_b.add_gate(Gate::Ry(0.6), &[4]);
    chain20_b.add_gate(Gate::Rx(-0.4), &[14]);

    let mut bp20 = TensorNetworkBpBackend::new(SEED, 32);
    bp20.init(20, 0).unwrap();
    bp20.apply_instructions(&chain20.instructions).unwrap();
    let mut bp20_b = TensorNetworkBpBackend::new(SEED, 32);
    bp20_b.init(20, 0).unwrap();
    bp20_b.apply_instructions(&chain20_b.instructions).unwrap();

    let mut mps20 = MpsBackend::new(SEED, 32);
    mps20.init(20, 0).unwrap();
    mps20.apply_instructions(&chain20.instructions).unwrap();
    let mut mps20_b = MpsBackend::new(SEED, 32);
    mps20_b.init(20, 0).unwrap();
    mps20_b.apply_instructions(&chain20_b.instructions).unwrap();

    // Unentangled cut between the two 10q chains -> exact [1.0].
    assert_eq!(
        bp20.schmidt_values(&(0..10).collect::<Vec<_>>()).unwrap(),
        vec![1.0]
    );

    // Single bridge cut (0..5) and interior 3q RDM cut match MpsBackend directly.
    for cut in [(0..5).collect::<Vec<_>>(), vec![3, 4, 5]] {
        let bp_s = bp20.schmidt_values(&cut).unwrap();
        let mps_s = mps20.schmidt_values(&cut).unwrap();
        assert_eq!(bp_s.len(), mps_s.len(), "20q cut {cut:?}: len mismatch");
        for (i, (&x, &y)) in bp_s.iter().zip(&mps_s).enumerate() {
            assert!(
                (x - y).abs() < 1e-9,
                "20q cut {cut:?} s[{i}]: bp={x} vs mps={y}"
            );
        }
    }

    // Two disconnected bridge cuts (0..5 U 10..15): exact Kronecker product of both bridge
    // spectra (compare against MPS one-SVD at both ends: 0..5 and 15..20).
    let two_bridge_cut: Vec<usize> = (0..5).chain(10..15).collect();
    let bp_two = bp20.schmidt_values(&two_bridge_cut).unwrap();
    let mps_left = mps20.schmidt_values(&(0..5).collect::<Vec<_>>()).unwrap();
    let mps_right = mps20.schmidt_values(&(15..20).collect::<Vec<_>>()).unwrap();
    let mut expected_two = Vec::with_capacity(mps_left.len() * mps_right.len());
    for &a in &mps_left {
        for &b in &mps_right {
            expected_two.push(a * b);
        }
    }
    let expected_two = crate::backend::schmidt::finish_schmidt_values(expected_two);
    assert_eq!(bp_two.len(), expected_two.len());
    for (i, (&x, &y)) in bp_two.iter().zip(&expected_two).enumerate() {
        assert!(
            (x - y).abs() < 1e-10,
            "20q two-bridge s[{i}]: bp={x} vs exact_kron={y}"
        );
    }
    let bp_ent = bp20.entanglement_entropy(&two_bridge_cut).unwrap();
    let expected_ent = mps20
        .entanglement_entropy(&(0..5).collect::<Vec<_>>())
        .unwrap()
        + mps20
            .entanglement_entropy(&(15..20).collect::<Vec<_>>())
            .unwrap();
    assert!(
        (bp_ent - expected_ent).abs() < 1e-9,
        "20q two-bridge entropy: bp={bp_ent} vs expected={expected_ent}"
    );

    // Polynomial 20q overlap_sq matches MpsBackend to < 1e-10.
    let bp_ov = bp20.overlap_sq(&bp20_b).unwrap();
    let mps_ov = mps20.overlap_sq(&mps20_b).unwrap();
    assert!(
        (bp_ov - mps_ov).abs() < 1e-10,
        "20q overlap_sq: bp={bp_ov} vs mps={mps_ov}"
    );
    assert!((bp20.overlap_sq(&bp20).unwrap() - 1.0).abs() < 1e-12);

    // 3. Clean error handling on wide cyclic overlap, wide multi-edge cuts, and mismatched widths.
    let (n_hh, edges_hh) = heavy_hex_graph(1, 2, Some(21));
    let hh_circ = kicked_ising_circuit(n_hh, &edges_hh, 2, FRAC_PI_8, -FRAC_PI_4);
    let mut bp_hh = TensorNetworkBpBackend::new(SEED, 8);
    bp_hh.init(n_hh, 0).unwrap();
    bp_hh.apply_instructions(&hh_circ.instructions).unwrap();
    assert!(matches!(
        bp_hh.overlap_sq(&bp_hh),
        Err(PrismError::BackendUnsupported { .. })
    ));
    let wide_multi_cut: Vec<usize> = (0..10).collect();
    assert!(matches!(
        bp_hh.schmidt_values(&wide_multi_cut),
        Err(PrismError::BackendUnsupported { .. })
    ));
    assert!(matches!(
        bp20.overlap_sq(&bp_hh),
        Err(PrismError::InvalidParameter { .. })
    ));
}

#[test]
fn plaquette_cache_populates_reuses_and_invalidates_on_state_mutation() {
    let edges = grid_edges(3, 3);
    let circuit = kicked_ising_circuit(9, &edges, 3, FRAC_PI_8, -FRAC_PI_4);

    let mut bp = TensorNetworkBpBackend::new(SEED, 16);
    bp.init(9, 0).unwrap();
    bp.apply_instructions(&circuit.instructions).unwrap();

    let obs: Vec<Vec<PauliTerm>> = (0..9)
        .map(|q| vec![PauliTerm::z(q)])
        .chain((0..9).map(|q| vec![PauliTerm::x(q)]))
        .collect();

    // First readout populates the plaquette identity-vertex cache (4 plaquettes in a 3x3 grid).
    let vals_before = bp.pauli_expectations(&obs).unwrap();
    let epoch_before = bp.state_epoch;
    {
        let state = bp.bp.borrow();
        assert!(state.plaquette_cache.is_valid_for(epoch_before));
        assert_eq!(state.plaquette_cache.cached_count(), 4);
    }

    // Second readout and 1q RDM reuse the cached plaquettes without changing epoch.
    let vals_again = bp.pauli_expectations(&obs).unwrap();
    assert_eq!(vals_before, vals_again);
    let _ = bp.reduced_density_matrix_1q(4).unwrap();
    assert!(bp.bp.borrow().plaquette_cache.is_valid_for(epoch_before));

    // Mutate with a unitary 1q gate (does not mark BP dirty, but increments state_epoch).
    let mut mut_circ = circuit.clone();
    let rx_gate = crate::circuit::Instruction::Gate {
        gate: Gate::Rx(0.85),
        targets: smallvec::smallvec![4],
    };
    bp.apply(&rx_gate).unwrap();
    mut_circ.add_gate(Gate::Rx(0.85), &[4]);
    assert_ne!(bp.state_epoch, epoch_before);
    assert!(!bp.bp.borrow().plaquette_cache.is_valid_for(bp.state_epoch));

    let bp_after_1q = bp.pauli_expectations(&obs[..9]).unwrap();
    let sv_after_1q = sv_expectations(&mut_circ, &obs[..9]);
    assert!(bp.bp.borrow().plaquette_cache.is_valid_for(bp.state_epoch));
    assert!(
        (bp_after_1q[4] - vals_before[4]).abs() > 1e-2,
        "1q mutation should visibly change <Z_4>"
    );
    for (q, (&a, &b)) in bp_after_1q.iter().zip(&sv_after_1q).enumerate() {
        assert!(
            (a - b).abs() < 1e-2,
            "3x3 grid after 1q mutation q[{q}]: bp={a} vs sv={b}"
        );
    }

    // Mutate with a 2q gate and verify cache invalidation and updated plaquette readout.
    let epoch_mid = bp.state_epoch;
    let rzz_gate = crate::circuit::Instruction::Gate {
        gate: Gate::Rzz(0.4),
        targets: smallvec::smallvec![4, 5],
    };
    bp.apply(&rzz_gate).unwrap();
    mut_circ.add_gate(Gate::Rzz(0.4), &[4, 5]);
    assert_ne!(bp.state_epoch, epoch_mid);
    assert!(!bp.bp.borrow().plaquette_cache.is_valid_for(bp.state_epoch));

    let bp_after_2q = bp.pauli_expectations(&obs[..9]).unwrap();
    let sv_after_2q = sv_expectations(&mut_circ, &obs[..9]);
    let max_err = bp_after_2q
        .iter()
        .zip(&sv_after_2q)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_err < 1e-2,
        "3x3 grid after 2q mutation max|<Z> err| = {max_err:.3e}"
    );

    // On a single 2x2 plaquette (no length-6 loops), post-mutation cached readout is exact.
    let p_edges = grid_edges(2, 2);
    let mut p_circ = kicked_ising_circuit(4, &p_edges, 3, FRAC_PI_8, -FRAC_PI_4);
    let mut bp2 = TensorNetworkBpBackend::new(SEED, 16);
    bp2.init(4, 0).unwrap();
    bp2.apply_instructions(&p_circ.instructions).unwrap();
    let p_obs: Vec<Vec<PauliTerm>> = (0..4).map(|q| vec![PauliTerm::z(q)]).collect();
    let _ = bp2.pauli_expectations(&p_obs).unwrap();
    let p_epoch = bp2.state_epoch;
    assert!(bp2.bp.borrow().plaquette_cache.is_valid_for(p_epoch));

    let rx0 = crate::circuit::Instruction::Gate {
        gate: Gate::Rx(0.85),
        targets: smallvec::smallvec![0],
    };
    bp2.apply(&rx0).unwrap();
    p_circ.add_gate(Gate::Rx(0.85), &[0]);
    assert!(
        !bp2.bp
            .borrow()
            .plaquette_cache
            .is_valid_for(bp2.state_epoch)
    );
    let bp2_vals = bp2.pauli_expectations(&p_obs).unwrap();
    let sv2_vals = sv_expectations(&p_circ, &p_obs);
    for (q, (&a, &b)) in bp2_vals.iter().zip(&sv2_vals).enumerate() {
        assert!(
            (a - b).abs() < 1e-11,
            "2x2 plaquette after 1q mutation q[{q}]: bp={a} vs sv={b}"
        );
    }
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_and_serial_2q_layers_are_bitwise_deterministic_and_cache_sqrt() {
    let (n, edges) = heavy_hex_graph(1, 2, Some(21));
    assert_eq!(n, 21);

    // 1. Commuting diagonal Rzz layers (apply_diagonal_2q_colored).
    let diag_circ = kicked_ising_circuit(n, &edges, 4, FRAC_PI_8, -FRAC_PI_4);
    // 2. General mixed Cx + Rzz layers (apply_general_2q_layered).
    let mut gen_circ = Circuit::new(n, 0);
    for layer in 0..4 {
        for q in 0..n {
            gen_circ.add_gate(Gate::Rx(0.35 + 0.03 * (q % 5) as f64), &[q]);
            gen_circ.add_gate(Gate::Ry(-0.2 + 0.02 * (layer as f64)), &[q]);
        }
        for (idx, &(u, v)) in edges.iter().enumerate() {
            if (idx + layer) % 2 == 0 {
                gen_circ.add_gate(Gate::Cx, &[u, v]);
            } else {
                gen_circ.add_gate(Gate::Rzz(-2.0 * FRAC_PI_4), &[u, v]);
            }
        }
    }

    let obs: Vec<Vec<PauliTerm>> = (0..n)
        .map(|q| vec![PauliTerm::z(q)])
        .chain(
            edges
                .iter()
                .map(|&(u, v)| vec![PauliTerm::z(u), PauliTerm::z(v)]),
        )
        .collect();

    for (label, circ) in [("diagonal", &diag_circ), ("general", &gen_circ)] {
        let mut bp_par = TensorNetworkBpBackend::new(SEED, 8);
        bp_par.init(n, 0).unwrap();
        bp_par.apply_instructions(&circ.instructions).unwrap();

        let mut bp_ser = TensorNetworkBpBackend::new(SEED, 8);
        bp_ser.init(n, 0).unwrap();
        crate::backend::with_serial_kernels(|| {
            bp_ser.apply_instructions(&circ.instructions).unwrap();
        });

        let vals_par = bp_par.pauli_expectations(&obs).unwrap();
        let vals_ser = bp_ser.pauli_expectations(&obs).unwrap();
        for (k, (&a, &b)) in vals_par.iter().zip(&vals_ser).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{label} obs[{k}]: par={a:.16} vs ser={b:.16}"
            );
        }
        assert_eq!(bp_par.bp_iterations(), bp_ser.bp_iterations());
        assert_eq!(
            bp_par.bp_residual().to_bits(),
            bp_ser.bp_residual().to_bits()
        );
        assert_eq!(
            bp_par.total_discarded().to_bits(),
            bp_ser.total_discarded().to_bits()
        );
        assert!(
            bp_par.total_discarded() > 0.0,
            "{label} must exercise truncation"
        );

        // Verify cached sqrt/inv_sqrt entries are valid inverses of each other.
        let mut needed = Vec::new();
        for (eid, edge) in bp_par.edges.iter().enumerate() {
            if edge.dim > 1 {
                needed.push((eid, 0, edge.dim));
                needed.push((eid, 1, edge.dim));
            }
        }
        bp_par
            .bp
            .borrow_mut()
            .ensure_sqrt_slots(&needed, &mut bp_par.jacobi);
        let bp_state = bp_par.bp.borrow();
        for &(eid, side, dim) in &needed {
            let slot = &bp_state.msg_sqrt[eid][side];
            assert!(slot.valid);
            for i in 0..dim {
                for j in 0..dim {
                    let mut prod = Complex64::new(0.0, 0.0);
                    for k in 0..dim {
                        prod += slot.r_mat[i * dim + k] * slot.r_inv[k * dim + j];
                    }
                    let expected = if i == j { 1.0 } else { 0.0 };
                    assert!(
                        (prod - Complex64::new(expected, 0.0)).norm() < 1e-8,
                        "{label} edge {eid} side {side} [{i},{j}]: {prod:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn disjoint_2q_layer_rolls_back_atomically_on_workspace_cap() {
    // 5-qubit state: build an entangled star around q2 with edges (2,3) and (2,4)
    // so q2 has bond_prod = 4 (d_u = 4 on a new edge (1,2)). Then apply a 2-edge
    // disjoint layer [(0, 4), (1, 2)] under workspace_cap = 10:
    // - Edge (0, 4) succeeds with chi: 1 -> 2 (site sizes 4 and 8 <= 10).
    // - Edge (1, 2) grows chi: 1 -> 2 on q2 (new_len = 2 * 4 * 2 = 16 > 10), failing.
    let mut bp = TensorNetworkBpBackend::new(SEED, 8);
    bp.init(5, 0).unwrap();

    let mut prep = Circuit::new(5, 0);
    for q in 0..5 {
        prep.add_gate(Gate::H, &[q]);
    }
    prep.add_gate(Gate::Rzz(-0.7), &[2, 3]);
    prep.add_gate(Gate::Rzz(-0.7), &[2, 4]);
    bp.apply_instructions(&prep.instructions).unwrap();

    let orig_edges = bp.num_edges();
    let orig_epoch = bp.state_epoch;
    let obs: Vec<Vec<PauliTerm>> = (0..5).map(|q| vec![PauliTerm::z(q)]).collect();
    let before_vals = bp.pauli_expectations(&obs).unwrap();

    bp.workspace_cap = 10;
    let mut failing_layer = Circuit::new(5, 0);
    failing_layer.add_gate(Gate::Rzz(-0.8), &[0, 4]);
    failing_layer.add_gate(Gate::Rzz(-0.8), &[1, 2]);
    let err = bp.apply_instructions(&failing_layer.instructions);
    assert!(
        matches!(err, Err(PrismError::ResourceLimit(_))),
        "expected ResourceLimit on second edge, got {err:?}"
    );

    // State, topology, and expectations must be unchanged after rollback.
    assert_eq!(bp.num_edges(), orig_edges);
    assert_eq!(bp.state_epoch, orig_epoch);
    let after_rollback_vals = bp.pauli_expectations(&obs).unwrap();
    for (q, (&a, &b)) in before_vals.iter().zip(&after_rollback_vals).enumerate() {
        assert!(
            (a - b).abs() < 1e-12,
            "q[{q}] changed after rollback: before={a} vs after={b}"
        );
    }

    // Subsequent gate + BP pass + readout must succeed cleanly with restored workspace cap.
    bp.workspace_cap = 1024;
    let mut follow_up = Circuit::new(5, 0);
    follow_up.add_gate(Gate::Rx(0.4), &[0]);
    follow_up.add_gate(Gate::Rzz(-0.5), &[0, 1]);
    bp.apply_instructions(&follow_up.instructions).unwrap();
    let final_vals = bp.pauli_expectations(&obs).unwrap();
    assert!(final_vals.iter().all(|v| v.is_finite()));
}

#[test]
fn simulate_device_fusion_matches_direct_backend_at_wide_width() {
    let (n, edges) = heavy_hex_graph(1, 2, Some(21));
    assert_eq!(n, 21);
    let circuit = kicked_ising_circuit(n, &edges, 3, FRAC_PI_8, -FRAC_PI_4);
    let obs: Vec<Vec<PauliTerm>> = (0..n)
        .map(|q| vec![PauliTerm::z(q)])
        .chain(
            edges
                .iter()
                .map(|&(u, v)| vec![PauliTerm::z(u), PauliTerm::z(v)]),
        )
        .collect();

    let sim_vals = simulate(&circuit)
        .backend(BackendKind::TensorNetworkBp { max_bond_dim: 8 })
        .seed(SEED)
        .expectation_values(&obs)
        .unwrap();

    let mut direct = TensorNetworkBpBackend::new(SEED, 8);
    direct.init(n, 0).unwrap();
    direct.apply_instructions(&circuit.instructions).unwrap();
    let direct_vals = direct.pauli_expectations(&obs).unwrap();

    for (k, (&a, &b)) in sim_vals.iter().zip(&direct_vals).enumerate() {
        assert!(
            (a - b).abs() < 1e-11,
            "21q device-fused vs direct obs[{k}]: sim={a:.16} vs direct={b:.16}"
        );
    }
}

#[test]
fn set_diag_edge_sqrt_matches_jacobi_evd_for_degenerate_spectra() {
    use super::bp::{BpState, ENV_SQRT_REG};
    use super::linalg::{JacobiWorkspace, ONE, ZERO, hermitian_psd_sqrt_and_inv_into};

    let cases: &[&[f64]] = &[
        &[1.0],
        &[0.0],
        &[0.5, 0.5],
        &[0.999_999, 1e-6, 0.0, 0.0],
        &[1.0, 1e-16, 1e-35, 0.0],
        &[0.0, 0.0, 0.0],
        &[0.4, 0.3, 0.2, 0.1, 1e-13, 1e-20],
    ];

    let mut ws = JacobiWorkspace::default();
    for (case_idx, &diag) in cases.iter().enumerate() {
        let dim = diag.len();
        let n2 = dim * dim;
        let mut mat = vec![ZERO; n2];
        for (i, &v) in diag.iter().enumerate() {
            mat[i * dim + i] = Complex64::new(v, 0.0);
        }

        let mut ref_r = vec![ZERO; n2];
        let mut ref_inv = vec![ZERO; n2];
        hermitian_psd_sqrt_and_inv_into(&mat, dim, ENV_SQRT_REG, &mut ws, &mut ref_r, &mut ref_inv);

        let mut bp = BpState::default();
        bp.msgs.push([vec![ONE], vec![ONE]]);
        bp.set_diag_edge_sqrt(0, diag);
        let slot = &bp.msg_sqrt[0][0];
        assert!(slot.valid);
        assert_eq!(slot.r_mat, bp.msg_sqrt[0][1].r_mat);
        assert_eq!(slot.r_inv, bp.msg_sqrt[0][1].r_inv);

        for k in 0..n2 {
            assert!(
                (slot.r_mat[k] - ref_r[k]).norm() < 1e-14,
                "case {case_idx} r_mat[{k}]: got {:?}, ref {:?}",
                slot.r_mat[k],
                ref_r[k]
            );
            assert!(
                (slot.r_inv[k] - ref_inv[k]).norm() < 1e-12,
                "case {case_idx} r_inv[{k}]: got {:?}, ref {:?}",
                slot.r_inv[k],
                ref_inv[k]
            );
        }
    }
}
