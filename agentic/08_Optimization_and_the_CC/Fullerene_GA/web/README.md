# C₆₀ portfolio export

Regenerate the JSON with `~/anaconda3/bin/python3 export_web.py` from `Fullerene_GA`.
Run the data checks with `/opt/homebrew/bin/node web/test_export.mjs`.

## Data files

**`ga_history.json`** comes from `ga_runs/C60_mu0.0_seed1.npz`, the successful
seed-1 run. It includes every saved best-cluster snapshot from the existing viewer.

| Key | Meaning and units |
| --- | --- |
| `source` | Relative path of the GA archive |
| `seed`, `mutation_probability` | Random seed and probability of mutation |
| `bond_cutoff_angstrom` | Bond distances are strictly below this cutoff (1.8 Å) |
| `frames` | Snapshots in mating order. Each adds `mating` (completed mating count) to the cluster keys below |
| `best_energy_eV_per_atom` | Best binding energy after every mating, in eV/atom. Entry `i` is mating `i + 1` |

The archive records the full energy curve from mating 1. The initial population at
mating 0 has no saved snapshot or energy entry.

**`c60_ref.json`** uses coordinates from `c60_ref.npy` and reference energy from
`step4_results.npz`. It has the same cluster keys, `bond_cutoff_angstrom`, and
`bond_lengths_angstrom`, whose `pentagon_edge` and `hexagon_hexagon_edge` are the
two bond lengths in Å, rounded to four decimals.

| Cluster key | Meaning and units |
| --- | --- |
| `coords_angstrom` | Centered `[x, y, z]` coordinates in Å, rounded to three decimals |
| `bonds` | Zero-based `[a, b]` atom index pairs, calculated before coordinate rounding |
| `ring_counts` | Counts of 5-, 6-, and 7-membered rings under keys `"5"`, `"6"`, and `"7"` |
| `pentagons` | Five zero-based atom indices per pentagon in cyclic order, with the last index bonded to the first |
| `energy_eV_per_atom` | Binding energy in eV/atom, rounded to six decimals |

**`relaxation_multistart.json`** contains the saved random-start relaxations from
`step4_results.npz`. Each energy is a binding energy in eV/atom, rounded to six decimals.

| Key | Meaning and units |
| --- | --- |
| `sizes` | Atom count for each energy row (10–24 and 60) |
| `energies_eV_per_atom` | One row of individual relaxed energies per size, in start order |
| `c20_isomer_names` | Names of the directly built C₂₀ isomers |
| `c20_isomer_energies_eV_per_atom` | Relaxed C₂₀ isomer energies in the same order as the names |
| `c60_ref_energy_eV_per_atom` | Relaxed reference C₆₀ energy for comparison |

## Viewer

`c60_viewer.js` exports `mountViewer(canvas, frames, opts)`. Give the canvas a
CSS-controlled size such as `display: block; width: 100%; aspect-ratio: 1 / 1`.
Pass the GA `frames` array or `[reference]` for a single cluster. Optional
`initialFrame` defaults to index `0` and `autoRotate` defaults to `true`.

```js
import { mountViewer } from "./c60_viewer.js";

const { frames } = await fetch("./ga_history.json").then(response => response.json());
const viewer = mountViewer(document.querySelector("canvas"), frames);
viewer.setFrame(frames.length - 1);
```

`setFrame(k)` switches to snapshot index `k` and keeps the current rotation.
`setFrames(frames, k)` replaces all frames (and the zoom) and shows index `k`.
A frame may carry `colors`, one `#rrggbb` per atom; without it every atom is blue (C0).
`setAutoRotate(enabled)` controls automatic rotation. Dragging pauses it, and the
system's reduced-motion preference disables it. Call `destroy()` when removing the viewer.
