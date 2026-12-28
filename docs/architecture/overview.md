# Architecture: Overview and Layered Design

How PRISM-Q is built. Terms are defined in the [Glossary](../glossary.md).

## Goals

- The fastest practical quantum circuit simulation in Rust. When goals conflict,
  performance is weighed first, then correctness, then maintainability.
- Correct simulation of the supported gate sets on every backend.
- A backend trait that a new simulation strategy implements without changes to the core.

## Non-goals

- Full OpenQASM 3.0 compliance; a practical subset is supported.
- GUI or notebook integration (library-first).
- Connections to hardware or a QPU.

## Layered design

A circuit flows top to bottom: OpenQASM text or a builder produces a backend-agnostic
IR, the route layer picks an engine for the terminal asked, the fusion pipeline rewrites
the gate stream for that engine, and the engine runs it. Programs with runtime control
flow and native QEC programs enter beside the circuit path and reuse its parts.

```mermaid
flowchart TD
    API["Public API: simulate, run_qasm, run_on (src/lib.rs)"]
    P["OpenQASM parser (src/circuit/openqasm/)"]
    IR["Circuit IR (src/circuit/mod.rs)"]
    DP["DynamicProgram: blocks of Circuit IR (src/circuit/dynamic/)"]
    QP["QecProgram (src/qec/)"]
    PL["Pulse compilation (src/pulse/, feature unstable-pulse)"]
    LIM["Memory caps and limits (src/limits/)"]
    R["Route and plan: Auto dispatch, Simulate::plan (src/sim/route.rs, dispatch.rs)"]
    F["Fusion pipeline and stage planner (src/circuit/fusion/)"]
    API --> P --> IR --> R
    API --> DP --> R
    API --> PL --> IR
    LIM --> R
    R --> F --> B["CPU backends (src/backend/)"]
    R --> EN["Specialized engines: stabilizer rank, Pauli, cubic phase, orbit, spectral DM, surrogate, supersite (src/engines/)"]
    R --> CS["Compiled samplers, noise, and trajectories (src/engines/compiled/, src/engines/noise/, src/engines/trajectory/)"]
    CS --> PAR["Sparse GF(2) parity maps (src/parity/)"]
    F --> G["GPU statevector, real statevector, stabilizer, density matrix, spectral DM (src/gpu/, feature gpu)"]
    F --> D["Distributed statevector (src/distributed/, feature distributed)"]
    API --> QP --> QS["QEC samplers, estimators, decoders (src/qec/)"]
    QS --> CS
```

Beside `src/sim/` and `src/backend/`, five top-level module trees support specialized
workflows:

- `src/engines/`: non-`Backend` simulation engines (`stabilizer_rank`, `clifford_register`,
  `fastnorm`, `unified_pauli` for SPP/SPD/PauliPath/MitM/PauliDagAd, `compiled`, `noise`,
  `trajectory`, `homological`, `hyper_tableau`, `cubic_phase`, `orbit`, `spectral_dm`,
  `surrogate`, `supersite`, `chronos`, `adjoint_gradient`, `calibration`).
- `src/optimization/`: MaxCut search on the graphs of `src/graphs.rs`, with starting cuts from
  the `chronos` engine or from the graph alone, and certified upper bounds.
- `src/limits/`: physical memory detection and layered cap resolution (`Limits`,
  `ResolvedLimits`, `PRISM_MAX_*`).
- `src/parity/`: sparse GF(2) parity matrix structures (`SparseParity`) and evaluation
  orders shared by compiled Clifford and QEC samplers.
- `src/pulse/`: closed-system and Lindblad pulse compilation behind `unstable-pulse`
  (also exposed as `prism_q.pulse` in Python).

The pages in this section follow that flow: the [parser and circuit IR](./ir.md),
[dynamic programs](./dynamic-programs.md), the [fusion pipeline](./fusion.md), the
[simulation engine and dispatch](./engine.md), the individual [backends](./backends.md),
[parameters, binding and gradients](./parameters.md), the
[compiled samplers](./samplers.md), [noise compilation](./noise.md), the
[QEC programs](./qec-programs.md) and their
[decoders](./qec-decoding.md), [threading, SIMD and memory layout](./threading-simd.md),
[causal cones and MaxCut](./maxcut.md), and the
[error model and public API surface](./api-surface.md).
