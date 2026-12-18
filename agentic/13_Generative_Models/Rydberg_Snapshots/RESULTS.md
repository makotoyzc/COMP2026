# Results so far, and how to read the plots

Rydberg snapshots project, week 13. Covers Steps 0–6 (2026-12-04) and Steps 6b–9
(2026-12-06). PLAN.md has the full check tables. This file explains what the numbers
and pictures mean.

## The answer in one paragraph

A small transformer (105k parameters), told only the laser detuning Δ and trained only
on photos, learns the photo distribution of a 15-atom Rydberg chain almost exactly. At
the Δ values it was trained on, its fidelity with the true quantum state is ≥ 0.999. At
Δ values where it saw **no photos at all**, right across the quantum phase transition,
it still gets fidelity 0.99 (worst 0.9898). Two simple models that also use only photos reach just
0.44–0.98 there. Its worst point is exactly at the transition, which is where the
physics changes fastest. It fails, as expected, when asked about Δ beyond the training
range.

## The setup in five lines

1. **Photo** = one measurement of all 15 atoms: a string of 0s (ground) and 1s
   (Rydberg). Blockade: no two neighboring 1s, so only 1,597 strings are possible.
2. **The truth**: we solve the Hamiltonian exactly, so we know the probability
   p(x | Δ) of every one of the 1,597 strings at every Δ.
3. **Training data**: 10,000 photos drawn from p at each of 42 Δ values. The model never
   sees p itself.
4. **The model** writes p_θ(x | Δ) atom by atom, as a product of 15 yes/no
   probabilities, so it can both **sample** photos and give the **exact probability** of
   any photo.
5. **Scoring**: because both p and p_θ are known for every string, we can compute the
   distance between them exactly. Nothing is estimated from samples.

## How to read the scores

| Score | What it is | Intuition | Good value |
|---|---|---|---|
| **KL** = Σ p log(p/p_θ) | how many extra nats per photo the model "wastes" compared with the truth | compare it with the entropy S (the photos' total randomness, 0.6–7 nats here). KL 0.019 at S = 5.7 means about 0.3 % of the information is wrong | 0 |
| **Fidelity F** = (Σ √(p p_θ))² | overlap of the model's quantum state with the true one. Valid because all amplitudes of this ground state are ≥ 0, so ψ = √p | the probability that a test "is this the true state?" says yes. F = 0.99 means it fails 1 time in 100 | 1 |
| **Leak** | probability the model puts on photos the blockade forbids | tells you whether it learned the hard rule | 0 |
| **Energy error** | energy of the model state ψ = √p_θ vs the exact ground energy | an out-of-sample test: energy needs ⟨σˣ⟩, which photos in the 0/1 basis never measure directly | 0 |
| **⟨M²⟩** | staggered order parameter, how much the photo looks like 1010…101 | it is 0 when disordered and grows in the ordered phase | match exact |

**The two baselines** (both use only photos):
- **Histogram**: count how often each string appears, with a little smoothing. It knows
  nothing about physics and needs photos at the exact Δ.
- **Product**: each atom is independent, with its own probability of being 1. It gets
  every single-atom average right but misses all correlations, including the blockade.

## Main numbers

| Where | Model KL | Model F | Histogram F | Product F |
|---|---|---|---|---|
| trained Δ, average of 42 | 0.0003 | ≥ 0.9991 | 0.97–0.998 | 0.45–0.9995 |
| held-out window, worst point (Δ = 0.6, the transition) | 0.019 | 0.990 | 0.61* | 0.51* |
| held-out single points (−0.5, 2.0, 3.0) | 0.0002 | 0.9999 | 0.97–0.997* | 0.78–0.999* |
| outside the training range, Δ = 5.0 | 0.0125 (seeds disagree, 0.001–0.035) | 0.989 | 0.993* | 0.995* |

\* At Δ values with no photos, the baselines have to borrow: the histogram from the
nearest trained Δ, the product with its atom averages interpolated in Δ.

---

## Plot by plot

### `figures/step1_phase.png` — the exact physics (no machine learning yet)

![](figures/step1_phase.png)

Six panels, each vs Δ, one curve per chain length N = 11, 15, 19, 23. The point: find
where the phase transition is, so we know where to hide data later.

- **Top left, N^{1/4}⟨M²⟩**: the order parameter, rescaled by the 2D Ising exponent so
  that the curves for all N should cross at the transition. They cross at 0.76, 0.71,
  0.68 for successive pairs of N, drifting **down**.
- **Top middle, Binder cumulant**: another quantity built to cross at the transition.
  It crosses at 0.61, 0.62, 0.63, drifting **up**. With one drifting down and the other
  up, the true value is trapped between 0.63 and 0.68. The literature value 0.654 is
  inside. (The extra crossing near −0.3 is an edge effect, ignored.)
- **Top right, N × gap**: the textbook way to find the transition, but here the curves
  only touch near 0.5 and never cross. With an odd number of atoms and open ends the
  ordered state is unique, so the gap never closes. Dropped.
- **Bottom left, photo entropy S**: how random the photos are. High on the disordered
  side, falling as the 1010…1 pattern takes over. Bigger N has more entropy (more
  atoms). It peaks near 0.25, a bit **before** the transition.
- **Bottom middle, G**: the correlation between two atoms half a chain apart. It is near
  0 in both phases and dips near the transition, where the correlation length is
  largest. It is negative because the two atoms sit an odd distance apart (on opposite
  sublattices).
- **Bottom right, fidelity susceptibility**: how fast the ground state changes when you
  nudge Δ. It is a sharp peak at the transition, getting sharper with N; the peaks move
  0.47 → 0.55 toward 0.654.

**Takeaway**: for N = 15 the transition features sit at Δ ≈ 0.5–0.65. So the held-out
window is 0.4–0.9 (shaded gray in later plots).

### `figures/step2_photos.png` — what the training data looks like

![](figures/step2_photos.png)

20 real training photos at three Δ values. Each row is one photo; a filled dot is an
excited atom.
- **Δ = −0.5 (disordered)**: a few scattered 1s, never two side by side. The end atoms
  (0 and 14) light up more often, because they have only one neighbor to block them.
- **Δ = 0.6 (at the transition)**: mostly 1010… but with **domain walls**, where the
  pattern slips by one site (look for "1001" or "0 0" gaps). These defects carry most
  of the randomness.
- **Δ = 3.0 (ordered)**: almost every photo is the perfect 101010…101.

### `figures/step2_kl_vs_photos.png` — how good is "just count the photos"?

![](figures/step2_kl_vs_photos.png)

KL of the plain histogram vs the number of photos M, at three Δ values (log–log).
- **Dots**: measured, averaged over 20 repeats.
- **Solid lines**: the exact expected value (each string's count is binomial, so it
  can be computed exactly). The dots sit on the lines, so the sampling and KL code are
  right.
- **Dotted lines**: the textbook rule (strings seen − 1)/2M. It is only right once
  every string has been seen many times. With our photo counts it is off by 1.5×, which
  is why the first version of this check failed.

**Takeaway**: at our 10,000 photos (x = 10⁴), the histogram is stuck at KL ≈ 0.08 at
Δ = −0.5 and 0.6. That is the bar the model has to beat.

### `figures/step3_baselines.png` — the two simple models

![](figures/step3_baselines.png)

In this plot each baseline gets photos at **every** Δ, including inside the gray window
(a best case for them). Blue = histogram, orange = product.
- **Left, KL (log scale)**: the product (orange) is terrible near the transition (KL ≈
  1, peaking at Δ = 0.4) because it ignores correlations. It is excellent deep in the
  ordered phase, because 101010… is nearly a product state. The histogram (blue) is
  flat at about 0.05 on the disordered side and slowly improves.
- **Middle, fidelity**: the same story. The product drops to F ≈ 0.45 at the transition,
  while the histogram never beats 0.97 on the disordered side.
- **Right, ⟨M²⟩**: both match the exact curve. So ⟨M²⟩ is a weak test; it cannot tell
  a good model from a bad one. KL and fidelity can.

### `figures/step4_loss.png` — training

![](figures/step4_loss.png)

- **Left**: the loss (−log p per photo, averaged over trained Δ) vs epoch. Dashed =
  training photos, solid = validation photos, black line = the floor, the exact entropy
  S, which no model can beat. The curves fall onto the floor within about 10 epochs.
  Train and val stay together, so the model isn't memorizing photos. (The first
  training point is high because it is averaged over the warm-up.)
- **Right**: the exact KL vs epoch (log scale), which zooms into the tiny gap above the
  floor that the left panel can't show. It falls from 0.015 to 0.0003 and is **still
  falling** at epoch 40, so longer training would help a little. The three seeds agree.

### `figures/step5_kl_fidelity.png` — the model at trained Δ

![](figures/step5_kl_fidelity.png)

Blue line with band = the transformer (mean and range of 3 seeds). Dots and squares =
the baselines. The gray band is the held-out window (no values shown there yet). Gaps in
the blue line are the held-out single points.
- **Left, KL**: the model (blue, about 10⁻⁴–10⁻³) is roughly 90× below the histogram
  and far below the product **at every trained Δ**. It is highest at the two trained Δ
  next to the window, 0.3 and 1.0, which are closest to the transition.
- **Middle, fidelity**: the model is a flat line at 1 (≥ 0.9991). The baselines drop
  away on the disordered side.
- **Right, leak**: the line is the exact probability the model puts on forbidden photos
  (2×10⁻⁵ to 10⁻⁴). The dots are the measured fraction of its 10,000 sampled photos that
  break the blockade. They come in steps of 1 violating photo in 30,000, and "0" sits at
  the bottom. Either way, the model learned the blockade on its own (< 0.03 % of
  samples).

**Why does the model beat the histogram on the very photos the histogram counts?**
The histogram treats all 1,597 strings separately, so rare strings get rough guesses.
The model shares what it learns: the rule "atom i is likely 1 if atoms i−1 and i−2
look like this" holds all along the chain and changes smoothly with Δ. So in effect
every Δ benefits from all 420,000 photos.

### `figures/step5_observables.png` — physics quantities from the model

![](figures/step5_observables.png)

Black dashed = exact. The blue model line mostly hides underneath it.
- **Panel 1, ⟨M²⟩**: the model sits on the exact curve.
- **Panel 2, ⟨σˣ⟩ per atom**: how strongly each atom is in a superposition of 0 and 1.
  Photos never measure this directly. It comes from ψ = √p. The model matches exactly;
  the histogram and product are visibly low on the disordered side.
- **Panel 3, energy error (log scale)**: the model is at 10⁻⁵–3×10⁻⁴ (0.001–0.03 %).
  The baselines are at 10⁻³–5×10⁻² (up to 5 %). This is the most convincing out-of-sample
  check, since energy was never part of training.
- **Panel 4, G(r)**: the correlation between two atoms r apart, at three Δ values.
  Lines = model, dashed = exact, x = histogram. It alternates sign: neighbors (r = 1) are
  anticorrelated (blockade), r = 2 positively correlated (the 101 pattern), and so on,
  dying out with distance. It is strongest at Δ = 0.3 (orange, nearest the
  transition). The model's lines are on the exact ones; the histogram's x's scatter at
  large r.

### `figures/step6_heldout.png` — the main result

![](figures/step6_heldout.png)

Now the model is evaluated on a fine grid every 0.05 in Δ, **including inside the dark
gray window where it had no photos**, so the blue curve there is its own guess. The
light gray band past 4 is outside the training range. Dashed verticals = held-out single
points. The dotted baselines borrow photos from trained Δ: orange = histogram of the
nearest trained Δ, green = product with atom averages interpolated in Δ.

- **Left, KL (log scale)**: the blue curve rises smoothly into the window, peaks at
  0.019 at Δ = 0.6, the transition, and comes back down by 1.0. Both baselines are 30–50×
  worse in the window. The orange histogram peaks where it switches from borrowing
  Δ = 0.3 photos to Δ = 1.0 photos. At the dashed held-out points the blue curve shows
  no bump at all: a single missing Δ is easy. Past 4.5 the blue band fans out, so the
  seeds disagree. That is extrapolation failing.
- **Middle, fidelity**: one dip to 0.990 at the transition, otherwise ≈ 1. The baselines
  fall off the bottom of the plot in the window.
- **Right, zoom on ⟨M²⟩ near the transition**: this shows **how** the model misses. Its
  curve (blue) runs slightly below the exact one (black dashed) inside the window, so it
  guesses an ordering that sets in a little later or more gradually than the real one.
  The orange histogram is a staircase, jumping at 0.65 where its borrowed Δ switches.
  The green product is smooth but too low.

**Takeaway**: given photos only on both sides of a phase transition, the model fills
in the transition itself with F ≈ 0.99. That is better than anything RydbergGPT tested
(they only interpolated between neighboring training points).

### `figures/step6b_widths.png` — how wide a gap can it bridge?

Same model, retrained from scratch three times with the photos removed from a narrower
(0.5–0.7) and a wider (0.2–1.1) window. "Gap" = distance between the nearest trained Δ
on either side: 0.4, 0.7 (the original), 1.1.

- **Left (KL):** the bump always sits at Δ ≈ 0.55–0.6, the transition, wherever the gap
  ends. Its height goes 0.003 → 0.019 → 0.096: about ×5 for every extra 0.35 of gap.
- **Middle (F):** ≥ 0.998, 0.990, 0.949. The wide gap is where it visibly fails, and the
  three seeds disagree (band).
- **Right (⟨M²⟩):** how it fails. With no data from 0.2 to 1.1 the model's order
  parameter turns on later and more slowly than the exact one: it guesses a smoother
  transition.

### `figures/step7_bigN.png` — 25 atoms, where counting fails

196,418 possible photos, still 10,000 per Δ, same model size.

- **Right:** the fraction of the exact probability on photos that never appear in the
  training set. 90 % near Δ = 0.3. A histogram cannot say anything about those photos.
- **Left and middle:** the histogram's KL is 0.3–1 and its fidelity drops to 0.6–0.8 on
  the disordered side. The transformer stays at KL ≈ 5e−4, F ≥ 0.998 at every trained
  Δ. Mean KL 0.0005 vs 0.31: about 600× better.
- **The window is harder at N = 25:** worst KL 0.10 (F 0.95) vs 0.019 at N = 15. The
  longer chain has a sharper transition, so the same gap hides more.

### `figures/step8_entanglement.png` — entanglement from photos alone

The model state ψ = √q, cut in two, Schmidt decomposition. Training never saw phases or
any off-diagonal quantity.

- **Left, middle (half-chain S vs Δ):** on top of the exact curve at trained Δ (within
  1.5 % of the peak). In the window: the peak height is right (0.314 vs 0.312 at N = 25),
  the falling edge is about 0.05 late.
- **Right (S at every cut, N = 25, Δ = 0.5, no photos):** the model even has the
  even/odd zigzag from the open ends; max error 0.021 out of 0.31.
- Past the training range (Δ = 5) the model state picks up entanglement the exact
  state does not have: another face of the failed extrapolation.

---

### `figures/step10_grid.png` — Step 10, a first step to 2D (12/17–18)

The same model and pipeline on a 5 × 5 square array with a hard nearest-neighbor blockade
(`grid2d.py`, `make_photos_2d.py`, `train.py --grid 5`, `check10_grid.py`, `check10_score.py`).
55,447 allowed photos (known count; 196,418 for the 25-atom chain), so all scores are exact.
The ordered phase is a checkerboard (13 atoms, corners included). On 5 × 5 the gap is smallest
at Δ = 0 (0.288 Ω) and ⟨M²⟩ rises fastest near Δ = 0.1 (`data/step10_scan_G5.npz`), so the
held-out window is Δ = 0.0–0.6 (same width as the chain's). One seed, 40 epochs, 985 s on MPS
(two more seeds were stopped: three at once ran at 62 s/epoch).

- **Checks:** basis 63 / 1,234 / 55,447 for L = 3, 4, 5 (brute force agrees for 3, 4); L = 3
  levels equal an independent dense build; Δ = −20: p(all 0) = 0.985 (1 − 25(Ω/2Δ)² ≈ 0.984);
  Δ = +20: p(checkerboard) = 0.992. Final validation loss 0.006 above the entropy floor.
- **Trained Δ:** KL 0.0006 mean (worst 0.0056), F 0.9997 (worst 0.9972). Smoothed histogram
  KL 0.187, F 0.917; histogram/model KL median 411 (102–826). Exact probability on photos never
  seen in training: up to 0.506 (Δ = −0.1).
- **Window (no photos):** KL 0.026 mean, worst 0.060 at Δ = 0.2; F 0.986 mean, worst 0.965.
  Better than the 25-atom chain (worst KL 0.10, F 0.95), likely because the odd array's corners
  pick one checkerboard and the order grows without a closing gap.
- **Past the training range (Δ = 4.2–5):** KL ≤ 0.0015, F ≥ 0.9992, unlike the chain.
- **Energy from √q:** within 0.45 % (trained and window). Leak onto blockade-breaking photos
  ≤ 1.1e−4.

## Caveats (what this does not show)

- **Clean photos.** They are drawn from the exact p. A real experiment adds detection
  errors (missed or false excitations); not modeled.
- **Easy held-out points.** The single held-out Δ values are only 0.1 from a trained Δ,
  so "interpolation works" there is a weak claim. The window is the real test.
- **Seeds share data.** The 3 seeds differ only in initialization, not in photos, so the
  bands show training noise, not data noise.
- **Not fully converged.** The KL was still falling at epoch 40, so all model numbers
  are slightly pessimistic.

## Files behind each result

| Result | Script | Data / figure |
|---|---|---|
| exact solver, phase diagram | `chain.py`, `check1.py` | `figures/step1_phase.png` |
| photos and split | `make_photos.py`, `check2.py` | `data/photos_N15.npz`, `figures/step2_*.png` |
| scores, baselines | `scores.py`, `baselines.py`, `check3.py` | `figures/step3_baselines.png` |
| model, training | `model.py`, `train.py`, `check4.py` | `data/ckpt/`, `figures/step4_loss.png` |
| trained-Δ scores | `score_models.py`, `check5.py` | `data/scores_N15.npz`, `figures/step5_*.png` |
| held-out Δ | `check6.py` | `data/step6_fine.npz`, `figures/step6_heldout.png` |
| gap width | `run_windows.sh`, `train.py --window`, `check6b.py` | `data/step6b_widths.npz`, `figures/step6b_widths.png` |
| N = 25 | `make_photos.py 25`, `train.py --N 25`, `check7.py` | `data/scores_N25.npz`, `figures/step7_bigN.png` |
| entanglement | `entangle.py`, `check8.py` | `data/step8_entanglement.npz`, `figures/step8_entanglement.png` |
| web page data, browser model | `export_web.py`, `web/*.js`, `web/test_*.mjs` | `web/*.json` |
