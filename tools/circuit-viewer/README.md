# Lichen circuit viewer

Explore a fixed example with one million gates on 128 qubits. The first 328 moments
use the wire layout of `random_circuit(128, 176, 42)`. The viewer varies the gate types
and generates the remaining moments from a fixed seed. It does not load QASM or run
a simulation.

Serve the directory from the repository root with Python 3.

```sh
python -m http.server 8000 --bind 127.0.0.1 --directory tools/circuit-viewer
```

Open [the viewer](http://127.0.0.1:8000/). Drag to pan and scroll or pinch to zoom.
Select a gate by number or click its symbol. Use the left and right arrows to step
through gates. Hold Shift to step through moments.

Run the regression tests with Node.js 24.

```sh
node --test tools/circuit-viewer/viewer.test.mjs
```
