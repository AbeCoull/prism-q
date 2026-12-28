"""Cut a random cubic graph with exact QAOA correlations as the guide."""

import numpy as np

import prism_q as pq

graph = pq.graphs.random_regular(400, 3, seed=42)
problem = pq.optimization.MaxCut(graph)
solver = problem.compile(engine="chronos", qaoa_depth=3)
print(f"{graph.num_edges} edges share {solver.report['evaluations']} distinct causal cones")

beta, gamma = np.array([0.5, 0.36, 0.2]), np.array([0.42, 0.66, 0.8])
for _ in range(50):
    value, by_beta, by_gamma = solver.expected_cut_and_gradient(beta, gamma)
    beta += 0.18 / graph.num_edges * by_beta
    gamma += 0.18 / graph.num_edges * by_gamma
print(f"mean cut of the QAOA state: {value:.2f}")

result = solver.solve(
    beta,
    gamma,
    decoding="spectral",
    refinement="hybrid",
    candidates=16,
    seed=105,
    compute_upper_bound=True,
)
pq.optimization.verify_cut(graph, result.assignment, result.objective)
print(f"best cut found: {result.objective}, proven upper bound {result.upper_bound}")

classical = problem.solve_classical("spectral", candidates=16, seed=105)
print(f"the same search without the circuit: {classical.objective}")
