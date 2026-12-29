# Causal Cones and MaxCut

`prism_q::engines::chronos` computes the edge correlations of a MaxCut QAOA state exactly,
and `prism_q::optimization` searches for large cuts, with those correlations or without
them. The two halves meet in one place: a list of one number per edge that steers where the
search starts.

| Number | Where | What it is |
|--------|-------|------------|
| `expected_cut` | `MaxCutSolution` | Mean cut over measurements of the QAOA state, exact up to rounding |
| `cut_size` | `MaxCutSolution` | Exact score of one assignment that a heuristic search found |
| `upper_bound()` | `MaxCutSolution` | Proven ceiling on every cut of the graph |

The score is not a measurement result, and a cut below the bound is not a proven maximum.
`is_proven_optimal()` is true only when the two meet.

## State

The circuit starts in the uniform superposition and applies, for each layer `t`,

```text
exp(-i β_t Σ_v X_v) · exp(-i γ_t C)        C = Σ_e w_e (1 - Z_u Z_v) / 2
```

In gates that is `Rzz(-γ_t w_e)` on every edge and `Rx(2 β_t)` on every vertex.
`circuits::maxcut_qaoa_circuit` builds it, and `QaoaCircuit::recognize` reads a graph and
its angles back out of a circuit of this shape. Recognition refuses anything else.

## Cones

Conjugating `Z_u Z_v` backward through one layer reaches one step further into the graph.
Everything outside distance `p` cancels, and so does a gate of layer `t`, counted from
zero, whose nearer end is at distance `p - t` or more. The cone of an edge is what is left.
On a graph of bounded degree its size depends on the depth and not on the number of vertices.

Cones repeat. Two edges whose cones an isomorphism maps onto each other, measured pair to
measured pair and weight to weight, have the same correlation. Color refinement gives every
cone a key that isomorphic cones share. It cannot separate all cones that differ, so a match
of keys starts a search for the vertex map, and only a map checked edge by edge merges two
cones. The search has a step budget. Running out keeps the cones apart, which costs one more
contraction and changes no value.

`recompile` compares the cones of a new graph with the ones already planned. After a local
change only the cones that reach it are planned again.

## Contraction

Each unmeasured vertex carries one bit per layer that reaches the observable, once for the
state and once for its adjoint. The two copies meet at the vertex's last cost gate, past
which its mixers cancel. Every gate is then a factor on two bits and the correlation is a sum
over all bits of a product of factors, the same sum a tensor network contracts.

Flipping every bit at once leaves the cost and mixer factors alone and negates the factor of
each measured vertex. With two of those the halves of the sum are equal, so one bit is held
at zero and the result doubled. That removes one bit from the messages it would have been in.

An elimination order fixes the size of the messages. The search takes the bit whose removal
adds the fewest pairs, repeats with random ties, and keeps the order with the least work.
Evaluation replays a flat program into buffers sized at compile time. The gradient walks the
same program backward and returns the derivatives by every angle for the price of a few
evaluations.

## Other routes

`ChronosRoute` selects how a cone is evaluated. All routes are exact, and they share no
contraction code, which makes each a check on the others.

- `Folded` is the contraction above.
- `Parity` propagates `Z_u Z_v` backward as a sum over the branches of its Pauli rotations.
  Which branches survive the uniform start is a linear system over GF(2). Solving it leaves
  free bits and factors that read linear forms of them. A set of factors passes on one value
  for each assignment of the forms its span shares with the span of the rest, so a message
  has the size of that intersection, which can be smaller than the set of shared bits.
  This route has no gradient.
- `Quotient` hands the cone's circuit to
  [Pauli quotient propagation](./pauli-quotient.md).
- `Auto` takes `Folded` and falls back to `Parity` for a cone past the message limit.

Every limit in `ChronosOptions` stops with `PrismError::ResourceLimit` and none truncates.
Buffer sizes are known once a cone is planned. An evaluation runs as many cones at once as
fit in `max_workspace_bytes`, so a tight limit costs time first, and a refusal means that one
cone alone does not fit. The answer is the same at every thread count.

## From correlations to a cut

`MaxCutSolver::solve` places `⟨Z_u Z_v⟩` at the edges of a sparse symmetric matrix and
computes its leading eigenvectors by filtered subspace iteration, which needs products with
the matrix only. The signs of an eigenvector are a cut, and so are the signs of a random
combination of eigenvectors. With minus one at every edge the same step rounds the plain
graph, and that is `ClassicalStart::Spectral`.

The search that follows reads only the graph and is the same for every start:

1. Greedy polish switches vertices that enlarge the cut until none does.
2. Annealing proposes random switches at falling temperatures.
3. A forest update grows a random induced forest and places its vertices optimally with all
   others fixed, by dynamic programming over the trees. It never lowers the cut.
4. The best candidates are perturbed along random walks and updated again, and a result that
   is no worse replaces the incumbent.

A start at position `i` of the list draws the same random numbers whatever the start is, so
two kinds of start are compared on equal streams. One seed gives one result at any thread
count unless a time limit cuts the run short.

`verify_cut` counts the final cut by a separate loop before a solution is returned.

```python
import prism_q as pq

problem = pq.optimization.MaxCut(pq.graphs.from_csv("graph.csv"))
solver = problem.compile(engine="chronos", qaoa_depth=3)
result = solver.solve(
    beta=[0.61, 0.46, 0.24], gamma=[0.42, 0.80, 0.94], seed=105, compute_upper_bound=True
)
print(result.objective, result.upper_bound, result.guaranteed_ratio)
baseline = problem.solve_classical("spectral", seed=105)
```

## Upper bound

For a simple cubic graph the smallest eigenvalue of the adjacency matrix bounds the cut.
`SpectralCertificate` proves a bound on that eigenvalue from the trace of a matrix
polynomial, computed exactly in integers, so no eigensolver has to be trusted. The derivation
is in the header of `src/optimization/certify.rs`, and `verify` recomputes the trace from the
graph. Computing or checking it takes time quadratic in the number of vertices.

Other graphs get the number of edges as their bound, with the reason in
`CutBound::NotAvailable`. A bipartite graph is recognized and cut whole, which is optimal.

## Cost by depth and route

Every edge of one random cubic graph with 10,000 vertices, on a Core Ultra 7 270K Plus with
24 threads, median of five runs. Each cell is compile time, then evaluation time at one set
of angles, in milliseconds.

| Depth | Cones evaluated | `Folded` | `Parity` | `Quotient` | `Folded` without grouping |
|-------|-----------------|----------|----------|------------|---------------------------|
| 2 | 6 | 12, 0.10 | 12, 0.09 | 11, 0.08 | 137, 15 |
| 3 | 12 | 17, 0.18 | 28, 0.11 | 59, 0.25 | 469, 63 |
| 4 | 26 | 26, 1.0 | 74, 0.39 | not run | 1766, 174 |
| 5 | 198 | 126, 31 | 951, 13 | not run | 5325, 502 |

The routes agree to `2e-15` in every cut probability.

- Grouping is what makes depth 5 cheap: 198 contractions stand for 15,000 edges.
- At depth 5 `Parity` evaluates in under half the time of `Folded` and compiles in about
  eight times as much. It pays back after some 45 evaluations, and only without gradients.
- A gradient costs about six evaluations.
- On one thread the depth 5 compile takes 1.07 s and an evaluation 0.17 s.

A solve of the same graph at depth 5 takes 1.3 s, compile included, of which 1.1 s is the
search. A certified upper bound adds 0.7 s.

## Do the correlations help the search

On random graphs, not measurably. Five random cubic graphs with 10,000 vertices were
searched from 32 starts under three seeds each. The spectral start sees only the graph.
The table gives the mean difference in edges cut, with its standard error over graphs.

| Start | Against spectral, same schedule | Against spectral, 3 s each | Against random, same schedule |
|-------|---------------------------------|----------------------------|-------------------------------|
| QAOA, depth 5 | -1.5 ± 1.1 | -1.6 ± 0.9 | +10.1 ± 1.3 |
| QAOA, depth 5, tuned angles | +0.3 ± 1.4 | +0.3 ± 1.5 | +11.9 ± 1.6 |

The mean cut is near 13,830. Triangle rich cubic graphs, 5-regular graphs and sparse random
graphs gave no lead beyond the scatter either. `solve_classical` is therefore the baseline to
run beside any result of `solve`.

Use the correlations when they are the goal: exact QAOA energies, gradients for angle tuning,
and the cut probability of every edge at vertex counts far past a statevector.

## Limits of the approach

- Vertex counts matter little and depth matters a lot. The cone of an edge of a cubic graph
  doubles with each layer until it wraps around the graph, and cycles inside it widen the
  messages.
- Dense graphs and high degrees fill the cone at once. Then the contraction is that of the
  whole graph and a statevector is the better tool up to its memory cap.
- The search scores unweighted graphs. The correlation engine takes edge weights.
