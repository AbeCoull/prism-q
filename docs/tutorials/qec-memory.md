# A QEC Memory Experiment

Goal: protect one bit in a distance-d repetition code for d rounds of noisy syndrome
extraction, decode the detector record, and report the logical error rate at three
distances.

The code stores a logical 0 in `d` data qubits, with an ancilla between each pair
measuring their parity `Z_i Z_{i+1}`. Before every round each data qubit flips with
probability `p`. A logical error is a majority of data qubits flipped at the end, which
the decoder must infer from parity changes alone.

## Build the program

In a `QecProgram`, every `measure_z` returns the index of the record it writes, and
detectors and observables are parities over records. Data qubits take the even indices,
ancillas the odd ones.

```python
from prism_q import Gate, QecBasis, QecNoise, QecProgram, QecRecordRef


def repetition_memory(distance, rounds, p, shots):
    data = [2 * i for i in range(distance)]
    ancillas = [2 * i + 1 for i in range(distance - 1)]
    qp = QecProgram(2 * distance - 1)
    qp.set_options(shots, seed=42)
    for q in data + ancillas:
        qp.reset(QecBasis.Z, q)

    previous = None
    for _ in range(rounds):
        qp.noise(QecNoise.x_error(p), data)
        for a in ancillas:
            qp.push_gate(Gate.cx(), [a - 1, a])
            qp.push_gate(Gate.cx(), [a + 1, a])
        current = []
        for a in ancillas:
            current.append(qp.measure_z(a))
            qp.reset(QecBasis.Z, a)
        for i, record in enumerate(current):
            refs = [QecRecordRef.absolute(record)]
            if previous is not None:
                refs.append(QecRecordRef.absolute(previous[i]))
            qp.detector(refs)
        previous = current

    final = [qp.measure_z(q) for q in data]
    for i, record in enumerate(previous):
        qp.detector([QecRecordRef.absolute(r) for r in (final[i], final[i + 1], record)])
    qp.observable_include(0, [QecRecordRef.absolute(final[0])])
    return qp
```

There are three kinds of detector. In the first round an ancilla outcome is compared with
the noiseless value 0, so the detector is that one record. In later rounds it is the
change since the previous round. After the last round the data qubits are measured and
each final detector checks their parity against the last ancilla outcome. Every detector
reads 0 when nothing went wrong.

The observable is data qubit 0. Each ancilla is reset after measurement, since a noisy
program may not reuse a measured qubit before a reset (a noiseless one may).

## Sample and decode

`detector_error_model()` derives from the noise annotations which detectors and
observables each error flips, and with what probability. The built-in union-find decoder
needs the graphlike form, where each mechanism flips at most two detectors.

```python
from prism_q import UnionFindDecoder

qp = repetition_memory(distance=5, rounds=5, p=0.05, shots=20_000)
model = qp.detector_error_model().decompose_graphlike()
print(qp.num_detectors, model.num_mechanisms)   # 24 25

result = qp.run()
predicted = UnionFindDecoder(model).decode(result.detectors)
failures = (predicted[:, 0] != result.observables[:, 0]).sum()
print(result.detectors.shape)                    # (20000, 24)
print(failures / result.total_shots)             # 0.00545
```

`result.detectors` and `result.observables` are `bool` arrays with one row per shot.
`decode` returns predicted observable flips in the shape of `observables`; a shot fails
when the prediction disagrees with what happened.

## Compare distances

```python
for distance in (3, 5, 7):
    qp = repetition_memory(distance, rounds=distance, p=0.05, shots=20_000)
    model = qp.detector_error_model().decompose_graphlike()
    result = qp.run()
    predicted = UnionFindDecoder(model).decode(result.detectors)
    decoded = (predicted[:, 0] != result.observables[:, 0]).mean()
    raw = result.logical_error_rates()[0]
    print(f"d={distance}: raw {raw:.4f}, decoded {decoded:.4f}")
# d=3: raw 0.1362, decoded 0.0235
# d=5: raw 0.2084, decoded 0.0054
# d=7: raw 0.2647, decoded 0.0008
```

`logical_error_rates()` counts shots whose observable flipped with no correction, so the
raw rate grows with distance: more rounds, more chances for qubit 0 to flip. The decoded
rate falls four to sevenfold per step in distance, as expected below threshold.

`model.to_text()` writes the model in the common detector error model text format, for
an external matching or belief-propagation decoder.

## Rotated surface code and decoder comparison

The repetition code corrects only one error axis and its detector error model is already
graphlike. A rotated surface code introduces Y errors that flip up to four detectors at
once, creating hyperedges in the detector error model.

Load a rotated surface code circuit in `.stim` format through `QecProgram.from_stim` (the
example below generates a distance 3, 3 round memory circuit in `.stim` text so it runs
on its own; pass the contents of any `.stim` file on disk the same way). Extract two
views of the detector error model: `raw_dem` keeps the full hypergraph for `BpOsdDecoder`
and `TesseractDecoder`, while `graph_dem = raw_dem.decompose_graphlike()` splits
hyperedges into graphlike edges for `MatchingDecoder`:

```python
from prism_q import (
    BpOsdDecoder,
    MatchingDecoder,
    QecBasis,
    QecCircuitNoise,
    QecProgram,
    TesseractDecoder,
)

stim_text = QecProgram.surface_memory(
    distance=3,
    rounds=3,
    basis=QecBasis.Z,
    noise=QecCircuitNoise.uniform(0.005),
).to_stim()

surface = QecProgram.from_stim(stim_text)
surface.set_options(shots=4_000, seed=42)
raw_dem = surface.detector_error_model()
graph_dem = raw_dem.decompose_graphlike()
sample = surface.run()
dets = sample.packed_detectors()
obs = sample.packed_observables()

matching = MatchingDecoder(graph_dem)
bposd = BpOsdDecoder(
    raw_dem,
    max_iterations=30,
    bp_method="min_sum",
    min_sum_scaling=0.625,
    osd_method="cs",
    osd_order=7,
)
bplsd_relay = BpOsdDecoder(
    raw_dem,
    localized_statistics=True,
    relay_legs=4,
)
tesseract = TesseractDecoder(
    raw_dem,
    det_beam=10,
    pqlimit=50_000,
    fallback="bplsd",
)

for name, decoder in (
    ("MWPM", matching),
    ("BP+OSD", bposd),
    ("BP+LSD+Relay", bplsd_relay),
    ("Tesseract", tesseract),
):
    ler = decoder.logical_error_rate(dets, obs)
    print(f"{name:14s}: {ler:.4f}")

report = tesseract.decode_detailed(dets)
print(
    f"Tesseract fallbacks={report.fallback_count}, "
    f"low_confidence={report.low_confidence_count}, "
    f"expansions={report.total_node_expansions}"
)
```

Each decoder fits a different regime:

- `MatchingDecoder` runs exact minimum-weight perfect matching on the decomposed
  graphlike DEM and is fast on surface codes at large distances.
- `BpOsdDecoder` decodes the full hypergraph directly without decomposition. Setting
  `localized_statistics=True` switches from global OSD to local cluster BP+LSD, and
  setting `relay_legs > 0` runs disordered memory Relay-BP legs after an unconverged
  flooding pass to escape trapping sets on surface and qLDPC codes.
- `TesseractDecoder` runs A* shortest-path search over the hypergraph directly, preserving
  correlated Y hyperedges. `fallback="bposd"` or `fallback="bplsd"` hands shots that hit
  `pqlimit` without a solution to belief propagation instead of returning a low confidence
  result, and `decode_detailed` reports the fallback and node expansion counts.

The [QEC guide](../guides/qec.md) covers the text program format, heralded erasure
decoding, Bravyi-Vargo multilevel splitting for rare logical error rates, postselection,
and the other QEC noise channels.

## In Rust

The Rust builder has the same shape, with `Result` returns. Decoding works on the packed
shot records directly:

```rust
use prism_q::{UnionFindDecoder, parse_qec_program, run_qec_program};

let program = parse_qec_program(
    "R 0 1 2 3 4
     X_ERROR(0.05) 0 2 4
     CX 0 1 2 1 2 3 4 3
     MR 1 3
     DETECTOR rec[-2]
     DETECTOR rec[-1]
     M 0 2 4
     DETECTOR rec[-3] rec[-2] rec[-5]
     DETECTOR rec[-2] rec[-1] rec[-4]
     OBSERVABLE_INCLUDE(0) rec[-3]",
)?;
let model = program.detector_error_model()?.decompose_graphlike()?;
let decoder = UnionFindDecoder::from_model(&model)?;
let result = run_qec_program(&program)?;
let predicted = decoder.decode_packed(&result.detectors)?;
let failures = (0..result.total_shots)
    .filter(|&shot| predicted.get_bit(shot, 0) != result.observables.get_bit(shot, 0))
    .count();
assert!(failures < result.total_shots / 10);
# Ok::<(), prism_q::PrismError>(())
```

That is one round at distance 3 in the text format. The same rotated surface code
comparison uses `QecProgram::from_stim` (or `parse_stim_circuit`), `MatchingDecoder`,
`BpOsdDecoder::with_options` with `.with_localized_statistics(true)` and
`.with_relay_legs(4)`, and `TesseractDecoder::with_options`:

```rust
use prism_q::{
    BpOsdDecoder, BpOsdOptions, MatchingDecoder, QecBasis, QecCircuitNoise, QecOptions,
    QecProgram, TesseractDecoder, TesseractFallback, TesseractOptions, run_qec_program,
};

let stim_text = QecProgram::surface_memory(
    3,
    3,
    QecBasis::Z,
    &QecCircuitNoise::uniform(0.005),
)?
.to_stim()?;

let mut surface = QecProgram::from_stim(&stim_text)?;
surface.set_options(QecOptions {
    shots: 1_000,
    seed: 42,
    ..QecOptions::default()
});
let raw_dem = surface.detector_error_model()?;
let graph_dem = raw_dem.decompose_graphlike()?;
let sample = run_qec_program(&surface)?;

let matching = MatchingDecoder::from_model(&graph_dem)?;
let bplsd_relay = BpOsdDecoder::with_options(&raw_dem, BpOsdOptions::default())?
    .with_localized_statistics(true)
    .with_relay_legs(4);
let tesseract = TesseractDecoder::with_options(
    &raw_dem,
    TesseractOptions::default()
        .with_fallback(TesseractFallback::BpLsd(BpOsdOptions::default())),
)?;

let _mwpm_ler = matching.logical_error_rate(&sample.detectors, &sample.observables)?;
let _bp_ler = bplsd_relay.logical_error_rate(&sample.detectors, &sample.observables)?;
let _tess_ler = tesseract.logical_error_rate(&sample.detectors, &sample.observables)?;
# Ok::<(), prism_q::PrismError>(())
```

[`examples/qec_memory.rs`](https://github.com/AbeCoull/prism-q/blob/main/examples/qec_memory.rs)
builds the multi-round repetition program with `QecProgram` methods and prints the same table.

Next: [Dynamic Circuits](./dynamic-circuits.md).
