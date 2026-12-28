import numpy as np
import pytest

import prism_q as pq
from prism_q import BackendKind, PauliObservable, PrismError, circuits, simulate


def brute_force(graph):
    n, edges = graph.num_vertices, graph.edges.astype(np.int64)
    states = np.arange(1 << (n - 1))
    sides = (states[:, None] >> np.arange(n)) & 1
    return int((sides[:, edges[:, 0]] != sides[:, edges[:, 1]]).sum(axis=1).max())


def test_graph_keeps_edge_order_and_reads_arrays():
    graph = pq.graphs.Graph(5, [(1, 0), (1, 2)])
    assert graph.edges.tolist() == [[0, 1], [1, 2]]
    assert (graph.num_vertices, graph.num_edges) == (5, 2)
    assert graph.neighbors(1) == [0, 2]
    assert graph.weights is None
    again = pq.graphs.Graph(5, graph.edges.astype(np.int64), weights=np.array([1.0, 2.0]))
    assert again.weights == [1.0, 2.0]


@pytest.mark.parametrize("edges", [[(0, 0)], [(0, 1), (1, 0)], [(0, 3)], [(0, 1, 2)], [(-1, 0)]])
def test_malformed_edges_raise(edges):
    with pytest.raises(PrismError):
        pq.graphs.Graph(3, edges)


def test_from_csv_reads_paths_and_reports_the_line(tmp_path):
    path = tmp_path / "graph.csv"
    path.write_text("u,v\n0,1\n1,2\n")
    assert pq.graphs.from_csv(path).num_vertices == 3
    assert pq.graphs.from_csv(str(path), num_vertices=9).num_vertices == 9
    path.write_text("u,v\n0,1\n1,x\n")
    with pytest.raises(PrismError, match="3") as raised:
        pq.graphs.from_csv(path)
    assert raised.value.kind == "parse"
    with pytest.raises(FileNotFoundError):
        pq.graphs.from_csv(tmp_path / "missing.csv")


def test_correlations_match_the_simulated_circuit():
    graph = pq.graphs.random_regular(10, 3, seed=42)
    beta, gamma = [0.52, 0.29], [0.45, 0.8]
    solver = pq.optimization.MaxCut(graph).compile(engine="chronos", qaoa_depth=2)
    circuit = circuits.maxcut_qaoa(graph, beta, gamma)
    simulation = simulate(circuit).backend(BackendKind.statevector())
    expected = [
        (1 - simulation.expectation(PauliObservable([(1.0, [(u, "Z"), (v, "Z")])])).mean) / 2
        for u, v in graph.edges.tolist()
    ]
    probabilities = solver.cut_probabilities(beta, gamma)
    np.testing.assert_allclose(probabilities, expected, atol=1e-10)
    value, by_beta, by_gamma = solver.expected_cut_and_gradient(beta, gamma)
    assert value == pytest.approx(sum(expected), abs=1e-9)
    assert solver.expected_cut(beta, gamma) == pytest.approx(value, abs=1e-12)
    step = 1e-5
    shifted = solver.expected_cut([beta[0] + step, beta[1]], gamma)
    assert (shifted - value) / step == pytest.approx(by_beta[0], abs=1e-3)
    assert by_gamma.shape == (2,)


def test_solve_reports_an_exact_score_and_keeps_the_expectation_apart():
    graph = pq.graphs.random_regular(14, 3, seed=7)
    problem = pq.optimization.MaxCut(graph)
    solver = problem.compile(qaoa_depth=1)
    result = solver.solve(
        beta=[0.39], gamma=[0.61], candidates=8, seed=105, compute_upper_bound=True
    )
    maximum = brute_force(graph)
    assert result.objective == maximum
    assert result.expected_cut < result.objective <= result.upper_bound
    assert result.guaranteed_ratio == result.objective / result.upper_bound
    uncut = pq.optimization.verify_cut(graph, result.assignment, result.objective)
    assert uncut == graph.num_edges - result.objective
    assert result.cut_probabilities.sum() == pytest.approx(result.expected_cut)
    diagnostics = result.diagnostics
    assert diagnostics["seed"] == 105
    assert diagnostics["termination"] == "completed"
    assert len(diagnostics["candidates"]) == 8

    for start in ("spectral", "random"):
        classical = problem.solve_classical(start, candidates=8)
        assert classical.objective == maximum
        assert classical.expected_cut is None
        assert classical.cut_probabilities is None


def test_a_seed_repeats_the_run():
    solver = pq.optimization.MaxCut(pq.graphs.random_regular(60, 3)).compile(qaoa_depth=1)
    runs = [
        solver.solve([0.39], [0.61], candidates=4, refinement="annealing", seed=3)
        for _ in range(2)
    ]
    np.testing.assert_array_equal(runs[0].assignment, runs[1].assignment)
    assert runs[0].diagnostics["candidates"] == runs[1].diagnostics["candidates"]


def test_unusable_requests_raise():
    graph = pq.graphs.Graph(3, [(0, 1), (1, 2)], weights=[1.0, 2.0])
    with pytest.raises(PrismError, match="unweighted"):
        pq.optimization.MaxCut(graph)
    problem = pq.optimization.MaxCut(pq.graphs.random_regular(8, 3))
    with pytest.raises(PrismError, match="engine"):
        problem.compile(engine="tensor")
    with pytest.raises(PrismError, match="route"):
        problem.compile(route="fast")
    with pytest.raises(PrismError, match="depth"):
        problem.compile(qaoa_depth=0)
    solver = problem.compile(qaoa_depth=1)
    with pytest.raises(PrismError, match="beta"):
        solver.solve([0.1, 0.2], [0.1])
    with pytest.raises(PrismError, match="decoding"):
        solver.solve([0.1], [0.1], decoding="sampling")
    with pytest.raises(PrismError, match="start"):
        problem.solve_classical(candidates=0)
    with pytest.raises(PrismError, match="time_limit"):
        problem.solve_classical(time_limit=-1.0)
    with pytest.raises(PrismError, match="claimed"):
        pq.optimization.verify_cut(problem.graph, [0] * 8, 1)
