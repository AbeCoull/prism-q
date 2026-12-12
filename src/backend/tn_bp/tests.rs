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
