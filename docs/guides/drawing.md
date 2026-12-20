# Drawing Circuits

A `Circuit` renders as a Unicode wire diagram for the terminal, as a heatmap of gate
density for circuits too large to read gate by gate, or as self-contained SVG of either.
Rendering reads the instruction list and simulates nothing.

## Text diagrams

`Display` draws the circuit with default options:

```rust
use prism_q::CircuitBuilder;

let circuit = CircuitBuilder::new_with_classical(3, 3)
    .h(0)
    .cx(0, 1)
    .rz(0.25, 1)
    .cx(1, 2)
    .ry(0.5, 2)
    .cz(0, 1)
    .t(2)
    .measure_all()
    .build();
println!("{circuit}");
# assert!(circuit.to_string().contains("Rz(0.2500)"));
```

```text
q[0]: ─H──@───────────────────────@──────M0────
          │                       │
q[1]: ────X───Rz(0.2500)──@───────Z──────M1────
                          │
q[2]: ────────────────────X───Ry(0.5000)──T─M2─
```

Gates pack into moments, the columns, so gates on disjoint qubits share one. `@`
marks a control, `X` the target of a CX, and `Mk` a measurement into classical bit `k`.
Angles print to four decimals, or as a fraction of π when they are one.

`draw(&TextOptions)` takes the layout options:

| Field | Default | Effect |
|-------|---------|--------|
| `fold_width` | 120 | Line width in characters before the diagram folds into stacked sections |
| `show_idle_wires` | `true` | Draw qubits that no gate touches |
| `show_barriers` | `true` | Draw barrier instructions |
| `max_qubits` | `None` | Draw at most this many wires and note how many were left out |
| `max_moments` | `None` | Draw at most this many moments and note the truncation |

A narrow fold splits the same circuit across sections, separated by a dashed rule:

```rust
use prism_q::{CircuitBuilder, TextOptions};

# let circuit = CircuitBuilder::new_with_classical(3, 3)
#     .h(0).cx(0, 1).rz(0.25, 1).cx(1, 2).ry(0.5, 2).cz(0, 1).t(2).measure_all().build();
let opts = TextOptions {
    fold_width: 40,
    ..TextOptions::default()
};
println!("{}", circuit.draw(&opts));
```

```text
q[0]: ─H──@──────────────────
          │
q[1]: ────X───Rz(0.2500)──@──
                          │
q[2]: ────────────────────X──
╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌
q[0]: ─────@──────M0────
           │
q[1]: ─────Z──────M1────
q[2]: ─Ry(0.5000)──T─M2─
```

`max_qubits` and `max_moments` crop a larger circuit to its corner:

```rust
use prism_q::TextOptions;
use prism_q::circuits::ghz_circuit;

let opts = TextOptions {
    max_qubits: Some(3),
    max_moments: Some(4),
    ..TextOptions::default()
};
let text = ghz_circuit(8).draw(&opts);
assert!(text.contains("and 5 more qubits"));
```

```text
q[0]: ─H──@──────────
          │
q[1]: ────X───@──────
              │
q[2]: ────────X───@──
  ... and 5 more qubits
  ... truncated at moment 4 of 8
```

By default, `draw` returns `summary()` above 64 qubits or 500 moments.
Set `max_qubits` for a wider register and `max_moments` for a deeper circuit.
Set both to inspect a corner of a circuit that exceeds both limits.
The summary includes gate counts, connectivity, a depth profile,
qubit activity, a heatmap, and a classification such as
`Clifford-only`. `summary()` works on a circuit of any size.

## Heatmaps

`heatmap(&TextOptions)` shows where the gates are, not what they are: one row per qubit,
one column per moment, a filled cell where a gate acts. Rows and columns are bucketed to
fit `fold_width`, and the legend gives the gate count each shade stands for. A
hardware-efficient ansatz shows its CX ladder as a diagonal band:

```rust
use prism_q::TextOptions;
use prism_q::circuits::hardware_efficient_ansatz;

let text = hardware_efficient_ansatz(8, 3, 42).heatmap(&TextOptions::default());
assert!(text.starts_with("Gate density heatmap (8 qubits x 17 moments)"));
```

```text
Gate density heatmap (8 qubits x 17 moments):
q[0]: █████ ███ █
q[1]: ████████████
q[2]: ██ ██████████
q[3]: ██  ██████████
q[4]: ██   ██████████
q[5]: ██    ██████████
q[6]: ██     ██████████
q[7]: ██      ███ ███ █
      0              16
  Legend: ' '=0  █=1
```

## SVG

`to_svg(&SvgOptions)` returns a complete `<svg>` document as a `String`. `to_svg_heatmap`
does the same for the heatmap and adds marginal activity bars and a color key. The bars
sum activity by qubit and by moment, and an operation counts once on every qubit it
touches, so a CX adds two to its moment total.

Open a heatmap with fewer than 5,000 cells to see tooltips. A cell for one qubit and
one moment names the gate and its operands when there is a single operation.
Grouped cells show the ranges and total activity.

```rust,no_run
use prism_q::SvgOptions;
use prism_q::circuits::{ghz_circuit, hardware_efficient_ansatz};

let opts = SvgOptions {
    auto_theme: true,
    animate: false,
    ..SvgOptions::default()
};
std::fs::write("ghz_5.svg", ghz_circuit(5).to_svg(&opts)).unwrap();
std::fs::write(
    "hea_12_heatmap.svg",
    hardware_efficient_ansatz(12, 4, 0xDEAD_BEEF).to_svg_heatmap(&opts),
)
.unwrap();
```

A filled dot marks a control and a circled plus the target of a CX. `q[0]` is the least
significant bit. Subscripts identify wires and rotation axes. Angles appear below gate
names in radians, to at most three decimal places, with scientific notation for small
values. Tooltips show the full angle when the SVG is opened directly or embedded inline
but not when it is embedded as an image, so each figure below links its full SVG.

Wide figures scroll horizontally, or with the arrow keys once focused, and follow the
book theme.

<figure class="circuit-figure">
<div class="circuit-scroll" role="region" aria-label="GHZ circuit" tabindex="0">
<img src="../diagrams/ghz_5.svg" alt="Five-qubit GHZ circuit: H on q[0], then a ladder of four controlled X gates.">
</div>
<figcaption>Each CX extends entanglement to the next qubit. <a href="../diagrams/ghz_5.svg">Open full SVG</a>.</figcaption>
</figure>

<figure class="circuit-figure">
<div class="circuit-scroll" role="region" aria-label="Gate density heatmap" tabindex="0">
<img src="../diagrams/hea_12_heatmap.svg" alt="Gate activity across 12 qubits and 25 moments of a hardware-efficient ansatz, with activity totals along both axes.">
</div>
<figcaption>Filled cells mark activity. The stepped pattern follows the CX ladders; bar labels give activity totals by qubit and moment. <a href="../diagrams/hea_12_heatmap.svg">Open full SVG</a>.</figcaption>
</figure>

The `SvgOptions` fields fall into four groups. Lengths are in SVG user units.

| Group | Fields | Default |
|-------|--------|---------|
| Theme | `dark_mode`, `auto_theme` | light; `auto_theme` embeds both themes and follows `prefers-color-scheme`, overriding `dark_mode` |
| Annotations | `show_legend`, `show_stats_header`, `show_topology` | all off: a legend of gate categories, a qubit, gate and depth line on top, and a qubit connectivity graph beside the circuit |
| Content | `show_idle_wires`, `show_barriers`, `max_qubits`, `max_moments`, `ellipsis_mode` | everything drawn; `ellipsis_mode: Some((first, last))` keeps the first and last moments with a gap between |
| Layout | `wire_spacing`, `moment_width`, `gate_height`, `gate_min_width`, `padding_*`, `font_size`, `control_radius`, `compact` | 64, 72, 46, 46, padding 64/32/24/32, 20 px, 4.2; `compact` shrinks spacing and fonts for dense embedding |

`animate` is off by default. Enabling it adds CSS animations, which a
`prefers-reduced-motion` query switches off.

```rust
use prism_q::SvgOptions;
use prism_q::circuits::qaoa_circuit;

let opts = SvgOptions {
    dark_mode: true,
    show_topology: true,
    ellipsis_mode: Some((3, 3)),
    ..SvgOptions::default()
};
let svg = qaoa_circuit(6, 3, 42).to_svg(&opts);
assert!(svg.starts_with("<svg"));
```

[`tools/gen_doc_diagrams.rs`](https://github.com/AbeCoull/prism-q/blob/main/tools/gen_doc_diagrams.rs)
regenerates the circuit images on this site with fixed seeds:

```bash
cargo run -p prism-q-tools --features parallel --bin gen_doc_diagrams
```

### Examples

Measurements add classical wires beneath the qubits: a double line is a classical bit,
and a dashed arrow joins a measurement to the bit it writes.

<figure class="circuit-figure">
<div class="circuit-scroll" role="region" aria-label="Measured Bell pair circuit" tabindex="0">
<img src="../diagrams/bell_2_measured.svg" alt="A Bell pair followed by measurements of q[0] into c[0] and q[1] into c[1].">
</div>
<figcaption>Each measurement writes to the corresponding classical bit. <a href="../diagrams/bell_2_measured.svg">Open full SVG</a>.</figcaption>
</figure>

The condition below X reads two bits. The dashed line crosses `c[1]` without a square
because only `c[0]` and `c[2]` enter the parity calculation. X flips `q[1]` if they
differ. The final measurement then writes to `c[1]`.

Drawing places each read after the measurement it depends on and before the next
write to that bit. Independent reads can share a moment. These dependencies can
add columns beyond the qubit depth reported by `Circuit::depth()`.

<figure class="circuit-figure">
<div class="circuit-scroll" role="region" aria-label="Classical feedback circuit" tabindex="0">
<img src="../diagrams/classical_feedback.svg" alt="Measure q[0] and q[2], flip q[1] if their results differ, then measure q[1].">
</div>
<figcaption>Arrows mark writes and squares mark reads. <a href="../diagrams/classical_feedback.svg">Open full SVG</a>.</figcaption>
</figure>

Barriers align authored layers. With `show_barriers: false` each boundary leaves a small
gap and no marker:

<figure class="circuit-figure">
<div class="circuit-scroll" role="region" aria-label="Parameterized ansatz circuit" tabindex="0">
<img src="../diagrams/hea_4.svg" alt="Two aligned layers of Ry and Rz rotations followed by controlled X ladders on four qubits, separated by a gap.">
</div>
<figcaption>The extra gap separates two layers, each with aligned Ry/Rz columns followed by a CX ladder. <a href="../diagrams/hea_4.svg">Open full SVG</a>.</figcaption>
</figure>

Use `prism_q::circuit::expand_qft_blocks(&circuit).to_svg(&opts)` to draw the gates
inside a QFT block:

<figure class="circuit-figure">
<div class="circuit-scroll" role="region" aria-label="Expanded quantum Fourier transform" tabindex="0">
<img src="../diagrams/qft_4.svg" alt="Four-qubit QFT expanded into Hadamards, controlled phase rotations, and final swaps.">
</div>
<figcaption>Controlled phases decrease with qubit separation; the final swaps reverse qubit order. <a href="../diagrams/qft_4.svg">Open full SVG</a>.</figcaption>
</figure>

## Interactive circuit viewer (Lichen)

Static SVGs suit documentation and papers up to a few hundred moments. To inspect a
much deeper circuit interactively in the browser, open the hosted
[Lichen circuit viewer](https://abecoull.github.io/prism-q/viewer/) (source in
[`tools/circuit-viewer/`](https://github.com/AbeCoull/prism-q/tree/main/tools/circuit-viewer)).
Lichen renders a fixed circuit of one million gates on 128 qubits with pan, zoom, dark
mode, and gate stepping using plain ES modules and no external runtime dependencies. It
does not parse custom QASM files or run a simulation; serve `tools/circuit-viewer`
locally with `python -m http.server` if you prefer an offline copy.
