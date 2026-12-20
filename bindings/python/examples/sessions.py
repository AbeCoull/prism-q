"""Run incremental Session operations, checkpointing, postselection, and forking."""

import numpy as np

from prism_q import CircuitBuilder, Gate, PauliObservable, Session

prefix = CircuitBuilder(4).h(0).cx(0, 1).cx(1, 2).cx(2, 3).build()
obs = PauliObservable([(1.0, [(0, "Z"), (3, "Z")])])

with Session(4, backend="statevector", seed=42) as session:
    session.apply_circuit(prefix)
    cp = session.checkpoint()
    print(f"checkpoint backend={cp.backend()}, bytes={cp.memory_usage()}")

    # Sweep a suffix rotation from the shared prefix without rebuilding the GHZ state.
    sweep = []
    for theta in (0.0, 0.5, 1.0):
        session.restore(cp)
        session.apply_gate(Gate.ry(theta), [0])
        sweep.append((theta, session.expectation(obs)))
    print("shared-prefix sweep:", [(t, round(val, 4)) for t, val in sweep])

    # Exact measurement outcome branching via project().
    session.restore(cp)
    p0 = session.project(0, 0)
    e0 = session.expectation(obs)
    session.restore(cp)
    p1 = session.project(0, 1)
    e1 = session.expectation(obs)
    assert np.isclose(p0 + p1, 1.0)
    print(f"postselected branches: p0={p0:.2f} (<ZZ>={e0:.2f}), p1={p1:.2f} (<ZZ>={e1:.2f})")

    # Rewind RNG for exact replay vs independent stochastic draw.
    session.restore(cp)
    draw_a = session.sample(shots=64)
    session.restore(cp)
    draw_b = session.sample(shots=64)
    assert np.array_equal(draw_a, draw_b)
    session.restore(cp, restore_rng=False)
    draw_c = session.sample(shots=64)
    assert not np.array_equal(draw_a, draw_c)

    # Fork independent sessions from the same checkpoint with distinct seeds.
    branch_a = session.fork(seed=101)
    branch_b = Session.from_checkpoint(cp, seed=202)
    branch_a.apply_gate(Gate.x(), [1])
    branch_b.apply_gate(Gate.z(), [1])
    print(
        f"forked counts: a={branch_a.sample_counts(shots=100)}, "
        f"b={branch_b.sample_counts(shots=100)}"
    )
