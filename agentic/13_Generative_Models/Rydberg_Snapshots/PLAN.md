# Can a Conditional Generative Model Learn a Quantum Simulator's Snapshots?

Week 13 agentic, Generative Models. Friday 2026-12-04.

A small, fully checkable version of RydbergGPT (Fitzek, Teoh, Fung, Dagnew, Merali,
Moss, MacLellan & Melko, [arXiv:2405.21052](https://arxiv.org/abs/2405.21052)): a
transformer that is told the Hamiltonian and generates measurement snapshots of a
Rydberg atom array. Background: Carrasquilla, Torlai, Melko & Aolita, *Reconstructing
quantum states with generative models*, Nat. Mach. Intell. 1, 155 (2019)
([arXiv:1810.10584](https://arxiv.org/abs/1810.10584)); the experiment this copies is
Bernien et al., *Probing many-body dynamics on a 51-atom quantum simulator*,
Nature 551, 579 (2017).

Jim's two conditions (talked 12/4), and how this meets them:
- **Model a probability distribution and sample from it.** The model writes down
  p(snapshot | Δ) explicitly, atom by atom, and samples from it.
- **Conditional, not RL.** The model is given a condition (the laser detuning Δ) and
  trained by maximum likelihood on snapshots. No agent, no environment, no reward.

This file has three parts: the plan, an explanation section (what the physics and
the model mean), and an update after each step with its plot (at the bottom).

## Status

| Step | What | Check | Status |
|---|---|---|---|
| 0 | Read the papers (sub-agents) | differences table filled | **done** 12/4 |
| 1 | Exact solver for the atom chain | known limits, count = Fibonacci | **pass** 12/4 |
| 2 | Make the snapshots | sampled KL vs exact → 0 | **pass** 12/4 (check changed, see update) |
| 3 | Baselines and the scoring code | scores on the exact answer are perfect | **pass** 12/4 |
| 4 | Conditional autoregressive transformer | val loss → the exact entropy floor | **pass** 12/4 |
| 5 | Score it at the trained Δ values | KL, fidelity, observables vs exact | **pass** 12/4 |
| 6 | Held-out Δ across the transition | the main result | **done** 12/4 + 12/6 (gap widths) |
| 7 | Bigger chain (N = 25): where counting fails | model vs histogram | **pass** 12/6 |
| 8 | Second condition or entanglement | model state √q vs exact entanglement | **done** 12/6 (entanglement) |
| 9 | Figures and write-up | browser model = PyTorch | **done** 12/6: portfolio page |
| 10 | 2D: the same model on a 5 × 5 square array | basis count, dense build, limits; scores vs exact | **done** 12/17–18: one seed, page `rydberg/2d/` |

Today: Steps 0–5, and 6 if time is left. Stop at every check. Nothing is committed yet.
Steps 0–3 done 12/4 (about 6 min of compute in total). Steps 4–5 and the first part of
6 done the same day (8 min of training for 3 seeds, 2 min of scoring). Steps 6b–9 done
12/6 (17 min window retrains, 16 min N = 25 training, 7 min scoring). Nothing committed yet.

## The question in one paragraph

A Rydberg quantum simulator holds a line of atoms in laser tweezers. Each run ends
with a photo: every atom is either excited (1) or not (0). The photos are random,
because each one is a quantum measurement, so what the machine really produces is a
probability distribution over on/off strings. That distribution changes with one
knob, the laser detuning Δ: at small Δ the strings look random, at large Δ they lock
into 1010…101, and in between there is a quantum phase transition. The project:
train a generative model that is **given Δ** and **samples photos**, then check it
against the exact answer. For a short chain the exact probability of every string is
known, so "did it learn the distribution?" has a number for an answer (the exact KL
divergence). The interesting test is a Δ the model never saw, right at the phase
transition, where the physics changes fastest.

---

## Explanation

### 1. Rydberg atoms and the blockade

Each atom has one outer electron. The laser can push it from the ground state
|g⟩ = 0 into a **Rydberg state** |r⟩ = 1, a very high orbit (principal quantum number
n ≈ 50–70). The orbit size grows like n², so the atom swells to about 0.1–1 μm. Two
Rydberg atoms have huge dipoles and repel strongly, with V(r) = C₆/r⁶. Inside the
**blockade radius**, the shift is so large that the laser can't excite a second atom.
Here the spacing is chosen so that **neighbors can't both be 1**, and atoms two or
more sites apart don't interact (Step 8 can add that back).

### 2. The Hamiltonian

With the blockade rule built in, each atom is a qubit and

  H = −(Ω/2) Σᵢ σˣᵢ − Δ Σᵢ nᵢ,  only on strings with no two neighboring 1s.

- σˣ flips an atom 0 ↔ 1 (the laser drive, strength Ω, set to 1).
- nᵢ = 1 if atom i is excited; −Δ nᵢ makes excitation cheap when Δ > 0.
- Δ ≪ 0: every atom stays 0. Δ ≫ 0: as many 1s as the blockade allows, 1010…101.

The sign in front of Ω is a choice of phase per atom and changes no probability.
With the minus sign, every off-diagonal element is ≤ 0, so the ground state has all
amplitudes ≥ 0 (Perron–Frobenius). That matters in section 5.

Use an **odd** N with open ends. Then 1010…101 fits exactly ((N+1)/2 excitations,
both end atoms on) and the ordered state is unique.

### 3. How many photos are possible?

Without the blockade, N atoms give 2ᴺ strings. With "no two neighboring 1s" the count
is the Fibonacci number F(N+2): 377 for N = 12, **1,597 for N = 15**, 196,418 for
N = 25. So for N = 15, the exact ground state lives in a 1,597 × 1,597 matrix, and
the exact probability of every photo is known.

### 4. What a photo is, in quantum terms

The ground state |ψ₀(Δ)⟩ is a superposition of all allowed strings. A photo is a
measurement of every atom in the 0/1 basis. It returns string x with probability

  p(x | Δ) = |⟨x | ψ₀(Δ)⟩|².

So the photos are samples from p(x | Δ), and that is the distribution the model must
learn.

### 5. Why the photos are enough here

Usually photos in one basis lose the phases of the wavefunction. Here they don't:
section 2 says every amplitude is ≥ 0, so ψ(x) = √p(x). A model that knows p(x | Δ)
therefore knows the whole quantum state. That gives checks the model was never
trained on, like ⟨σˣ⟩ and the energy:

  ⟨σˣᵢ⟩ = Σₓ √(p(x) p(xⁱ)),  xⁱ = x with atom i flipped (terms that break the
  blockade are zero),

and the **fidelity** with the exact state, F = (Σₓ √(p(x) p_θ(x)))².

### 6. The model: autoregressive, conditioned on Δ

The model writes the probability of a photo one atom at a time:

  p_θ(x | Δ) = p_θ(x₁ | Δ) · p_θ(x₂ | x₁, Δ) · p_θ(x₃ | x₁ x₂, Δ) · …

Each factor is a 0-or-1 probability (a Bernoulli). A small decoder-only transformer
outputs them: tokens are the atoms so far, and Δ enters as a learned embedding added
to every position (the "condition").

- **Training:** maximum likelihood, meaning minimize −log p_θ(x | Δ) averaged over the
  training photos (cross-entropy). The same loss as a language model, and the same as
  Tuesday's binary cross-entropy for MNIST pixels.
- **Sampling:** pick Δ, draw x₁, feed it back, draw x₂, …, up to x_N. Exact samples,
  no Markov chain.
- **Blockade:** the model can learn it, or we can force it (if x_{i−1} = 1, set
  p(xᵢ = 1) = 0). Step 5 reports the violation rate of the learned version before
  forcing anything.

### 7. The loss has a known floor

Cross-entropy can't go below the **Shannon entropy** of the true distribution,
S(Δ) = −Σₓ p(x|Δ) log p(x|Δ), and the gap is exactly the KL divergence:

  loss(Δ) = S(Δ) + KL(p ‖ p_θ).

For N = 15 both S(Δ) and KL are computed exactly by summing over all 1,597 strings.
So the training curve has a known floor at every Δ.

### 8. Compared with Tuesday

| Tuesday (notebook 13) | Here |
|---|---|
| P1: KL divergence, sampled vs closed form | Step 2 does the same on photos; the exact KL is the main score |
| MNIST pixels, binary cross-entropy | atoms, binary cross-entropy |
| VAE: decode a random latent point | autoregressive: draw one atom at a time |
| VAE gives only a bound on p(x) | this model gives p(x) exactly |
| unconditional | conditioned on Δ |
| "does it look like a 7?" | exact KL, fidelity, energy vs the right answer |

### 9. The phase transition

At small Δ the ground state is **disordered**. At large Δ it is the **Z₂-ordered**
state 1010…101 (Z₂ because there are two such patterns in a long chain, shifted by
one site). In between is a continuous transition in the 2D Ising universality class
(Fendley, Sengupta & Sachdev, PRB 69, 075106 (2004)). Near it the correlation length
grows, the photos look most varied, and the entropy changes fastest. That is where a
model has the most to get right, and where Step 6 hides data from it.

Order parameter: the staggered occupation M = (1/N) Σᵢ (−1)ⁱ nᵢ, and the correlation
G(r) = ⟨nᵢ nᵢ₊ᵣ⟩ − ⟨nᵢ⟩⟨nᵢ₊ᵣ⟩.

### 10. Why not just count the photos?

For N = 15 there are only 1,597 possible photos. With 10,000 photos per Δ, the
**histogram** (count each string, divide) is already a decent estimate of p. So at
trained Δ values, a model that only matches the histogram has learned nothing
special. The model has to win where a histogram can't:
- **A Δ with no photos at all** (Step 6). A histogram has nothing to count.
- **A bigger chain** (Step 7). N = 25 has 196,418 possible photos, far more than the
  training photos, so most strings are never seen even once.

## Words used here

- **Rydberg state, blockade radius**: section 1.
- **Detuning Δ, Rabi frequency Ω**: the two laser knobs; Ω = 1 sets the energy unit.
- **Snapshot / photo**: one measured on/off string of all N atoms.
- **Constrained basis**: only the strings with no two neighboring 1s.
- **Autoregressive**: generates one atom at a time, each based on the ones before.
- **Conditional model**: p(x | Δ), the condition is an input, not something learned.
- **Maximum likelihood**: train by making the training photos as probable as possible
  (minimize −log p).
- **Shannon entropy S**: −Σ p log p, the floor of the loss.
- **KL divergence**: KL(p ‖ q) = Σ p log(p/q) ≥ 0, zero only if q = p.
- **Fidelity F**: overlap of the model state and the exact state, 1 = identical.
- **Z₂ order, staggered occupation M, correlation G(r)**: section 9.
- **Held-out Δ**: values with no training photos at all.
- **Product baseline**: atoms independent, p(x|Δ) = Πᵢ pᵢ(xᵢ|Δ). Gets every ⟨nᵢ⟩
  right and every correlation wrong.

## Known answers

| Quantity | Value | Source |
|---|---|---|
| Allowed strings, open chain | F(N+2): 377 / 1,597 / 196,418 for N = 12 / 15 / 25 | counting (section 3) |
| Δ → −∞ | all atoms 0, S → 0 | section 2 |
| Δ → +∞, odd N | the single string 1010…101, S → 0 | section 2 |
| Ω = 0 | no superposition, p is one string | section 2 |
| Sign of amplitudes | all ≥ 0 with −Ω/2 | Perron–Frobenius |
| Loss floor | S(Δ), exactly | section 7 |
| Transition class | 2D Ising | Fendley, Sengupta & Sachdev 2004 |
| Transition point Δ_c/Ω for this model (blockade only, no longer-range tail) | **0.654** (FSS: U/w = −1.308 with w = Ω/2, U = −Δ). Step 1 brackets it: 0.631 < Δ_c < 0.684 | FSS 2004 Eq. (3); Sachdev, Sengupta & Girvin PRB 66, 075128 (2002) |
| Same, with the real 1/r⁶ tail | ≈ 1.4 at R_b/a = 1.69 (read off a plot, ±0.05), about twice the blockade-only value | Keesling et al. 2019, Ext. Data Fig. 2a |
| RydbergGPT setup | 2D square lattice, full 1/r⁶; graph-network encoder + 3-block decoder, d_model 32, 8 heads, 66,562 parameters; 10⁵ QMC photos per point; checks energy, ⟨σˣ⟩, staggered M (no KL or fidelity) | arXiv:2405.21052 Tables I–III |

## Predictions (written before running)

| Question | Prediction | Why |
|---|---|---|
| Where KL is largest, at trained Δ | at the transition | photos most varied, correlations longest |
| Product baseline KL vs Δ | ≈ 0 far from the transition, largest at it | correlations only matter there |
| Learned blockade violations | < 0.1 % of samples | it is a strict local rule |
| Fidelity at trained Δ, N = 15 | > 0.99 | small, smooth distribution |
| Held-out Δ inside the training range | close to trained Δ (smooth interpolation) | p(x\|Δ) changes smoothly at finite N |
| Held-out window covering the whole transition | KL clearly worse there | the model has to guess the shape of the change |
| Δ outside the training range (extrapolation) | poor | nothing to interpolate from |
| N = 25 vs histogram | model wins clearly | most strings are never seen |
| Energy from the model (never trained on it) | within about 1 % of exact | follows from high fidelity |

## Ground rules

- Short, readable code. No try/except fallbacks, no silent defaults.
- The physics is numpy + scipy.sparse (no QuTiP), so every line can be read.
  PyTorch only for the model, written out by hand (no Hugging Face classes).
- **No RL**: no agent, no environment, no reward. Training is maximum likelihood on
  photos only. The model never sees energies or wavefunctions.
- Fixed seeds. Every number in Updates comes from a script in this folder.
- Time one unit (one diagonalization, one epoch) before any long run. Anything over
  about 10 minutes gets an estimate first and saves partial results.
- Stop at each step's check, write its update (numbers + plot), and wait before the
  next step.
- Plots use matplotlib defaults and go to `figures/stepN_*.png`.
- Everything is simulated, no lab data, so the folder is safe for the public fork.
  `data/` (photos, exact distributions, model weights) is git-ignored.
- Commit only when I say so, with no Claude co-author lines.
- Python: `~/anaconda3/bin/python3` (numpy 2.3.5, scipy 1.16.3, torch 2.15, MPS on).
  Nothing new to install.

## Files (planned)

| File | Step | What |
|---|---|---|
| `chain.py` | 1 | constrained basis, sparse H, ground state, p(x\|Δ), observables |
| `check1.py` | 1 | limits, counts, full-space comparison, phase-diagram plot |
| `make_photos.py` | 2 | sample photos at every Δ → `data/photos_N{N}.npz` |
| `check2.py` | 2 | sampled vs exact KL |
| `scores.py` | 3 | exact KL, fidelity, ⟨n⟩, M, G(r), ⟨σˣ⟩, energy, violations (one place, used for every method) |
| `baselines.py` | 3 | histogram and product models |
| `model.py` | 4 | conditional autoregressive transformer |
| `train.py` | 4 | maximum-likelihood training, checkpoints in `data/ckpt/` |
| `check5.py`, `check6.py`, `check7.py` | 5–7 | score tables and plots |

---

## Steps

### Step 0 — Read the papers (about 10 min)

Fan out sub-agents in parallel:
1. RydbergGPT (arXiv:2405.21052): how the Hamiltonian is given to the model, model
   size, training data size, which observables they check, how they test unseen
   parameters.
2. Carrasquilla et al. 2019 (arXiv:1810.10584): which state and which measurements,
   and how they score the reconstruction (fidelity, KL, observables).
3. The transition point Δ_c/Ω of the nearest-neighbor-blockade chain (Fendley,
   Sengupta & Sachdev 2004; Keesling et al. 2019; any recent experiment that maps it),
   with the exact Hamiltonian convention each uses, so the number can be converted to
   ours.

**Check 0:** a table "theirs vs here" is filled in under Step 0 in Updates, and
anything that should change Steps 1–6 is written into those steps before any code.

### Step 1 — Exact solver for the chain

`chain.py`: list the allowed strings (no two neighboring 1s) as integers, build H as
a scipy.sparse matrix in that basis, lowest eigenvector with `eigsh`, then p = ψ².

**Check 1** (all must pass):
1. Basis size is F(N+2) for N = 5 … 25.
2. For N = 10, the same answer as the full 2¹⁰ space with a large neighbor
   interaction V instead of the hard rule: the ground energy approaches ours as V
   grows.
3. Limits: Δ = −20 gives p(all 0) > 0.99; Δ = +20 gives p(1010…101) > 0.99; Ω = 0
   gives a single string.
4. All amplitudes ≥ 0 (after fixing the overall sign).
5. Phase diagram: M², S(Δ) and the half-chain correlation vs Δ for N = 11, 15, 19,
   23; estimate Δ_c from where the curves for different N cross (Binder-style), and
   compare with the Step 0 value.

Plot: `figures/step1_phase.png`. Time the N = 25 diagonalization for Step 7.

### Step 2 — Make the photos

`make_photos.py`: N = 15, Δ from −1 to 4 in steps of 0.1 (51 values), 10,000 photos
each, drawn from the exact p(x|Δ). Save the exact p too (for scoring only, never for
training).

Split by Δ:
- **Train**: most Δ values.
- **Held-out window**: a band of Δ around Δ_c (width set after Step 1, e.g. 0.6), no
  photos at all from there.
- **Held-out points**: a few single Δ values far from Δ_c, to test easy interpolation.
- **Outside**: Δ > 4 (a few values, made for Step 6 only).

**Check 2** (Tuesday's P1 again): the KL between the photo histogram and the exact p,
as a function of the number of photos, matches its exact expected value (each
string's count is binomial, so E[KL] can be summed exactly). The large-M rule
(strings seen − 1)/(2 × photos) is drawn too, as a guide. (Changed 12/4: the first
version tested only the large-M rule, which turned out to be the wrong test; see the
Step 2 update.) Plot `figures/step2_kl_vs_photos.png`, plus a few
photos drawn as rows of dots at three Δ values (`figures/step2_photos.png`).

### Step 3 — Baselines and scoring code

`scores.py`: everything in section 5 and 9, computed from any model that can give
p(x|Δ) for all 1,597 strings. `baselines.py`: the histogram (with a tiny smoothing so
unseen strings aren't log 0) and the product model.

**Check 3:**
1. Scores on the exact p give KL = 0, F = 1, energy = exact ground energy, and
   ⟨σˣ⟩ from the √p formula equals ⟨ψ|σˣ|ψ⟩ computed directly.
2. Product baseline gets ⟨nᵢ⟩ exactly right and G(r) wrong.
3. Table of both baselines' KL and F vs Δ (`figures/step3_baselines.png`).

### Step 4 — Train the conditional transformer

`model.py`: decoder-only transformer, 2–3 layers, width 64, 4 heads, causal mask, a
start token, Δ through a small linear layer added to every position. About 50k–100k
parameters. Output: one logit per atom. `train.py`: AdamW, batch 512, photos from all
training Δ mixed together, MPS.

Time one epoch first, then estimate the full run.

**Check 4:**
1. Val loss (held-out photos at *trained* Δ values) approaches the exact floor
   S(Δ), averaged over Δ. Plot `figures/step4_loss.png`: train and val loss vs epoch
   with the floor as a line.
2. The gap loss − S = KL is positive at every Δ (if it goes negative, something is
   wrong in the floor or the loss).
3. No growing train/val gap (no memorizing the photo list).

### Step 5 — Score it at the trained Δ values

`check5.py`: with the trained model, compute p_θ(x|Δ) for all 1,597 strings at
every trained Δ, plus 10,000 sampled photos.

**Check 5:** one table and one figure per score, model vs histogram vs product vs
exact. Report both fidelity conventions, F_C = Σ√(p p_θ) (Carrasquilla et al.) and
F = F_C², and average over the last few checkpoints or 3 seeds instead of picking the
best one (Step 0):
- KL and fidelity vs Δ (`figures/step5_kl_fidelity.png`),
- M², G(r) at three Δ values, ⟨σˣ⟩ and energy vs Δ (`figures/step5_observables.png`),
- blockade violation rate of the sampled photos (before any forcing).

### Step 6 — Held-out Δ across the transition (main result)

`check6.py`: same scores at the held-out points, inside the held-out window, and
outside the training range. Shade the held-out window on every plot.

**Check 6:** KL, fidelity and M² vs Δ, with the held-out window shaded, for the model
and the product baseline (the histogram has nothing to show there). Then retrain
with a wider and a narrower window: how wide can the gap in the data be before the
model misses the transition? Plot `figures/step6_heldout.png`.

### Step 7 — Bigger chain (N = 25)

Same pipeline at N = 25 (196,418 strings; exact p still fits in memory), same 10,000
photos per Δ.

**Check 7:** what fraction of strings are never seen in training, and KL and fidelity
for model vs histogram vs product. Expected: the histogram falls apart, the model
doesn't. Plot `figures/step7_bigN.png`.

### Step 8 — Stretch (pick one)

- **Second condition**: add the next-neighbor tail V₂ = C₆/(2a)⁶ as a second knob,
  so the model is p(x | Δ, R_b/a). With a longer blockade, a Z₃ phase (100100…)
  appears. Does one model cover both phases?
- **Condition on N**: train on N = 11, 15, 19, generate at N = 23, check against
  exact.
- **Entanglement**: half-chain entanglement entropy of the model state ψ_θ = √p_θ
  (exact for N = 15), vs Δ, against the exact value. It should peak at the transition.

### Step 9 — Figures and write-up

Final table (Steps 5–7), the held-out plot, photos drawn as rows of dots (real vs
generated, side by side). Short write-up for the portfolio site, and for the 12/8
presentation if it is picked.

---

## Updates

One section per step, filled in when its check is done. Each one has the date and
command, the run time, the check table, the plot, and what happened on the way
(failures included). Template:

    ### Step N — title
    Run YYYY-MM-DD, `python stepN_name.py`, run time.
    ![what it shows](figures/stepN_name.png)
    **Check N: pass / fail.**
    | Check | Result | Needed |
    What happened on the way: ...
    What it means: ...

### Step 0 — Read the papers

Run 2026-12-04, three sub-agents in parallel, each reading the full text (about 3 min).
**Check 0: done.** Table filled, plan changes made (listed below the table).

| | RydbergGPT (2405.21052) | Carrasquilla et al. (1810.10584) | Here |
|---|---|---|---|
| System | 2D square lattice, L = 5–16, full C₆/r⁶ tail, R_b/a = 1.15 | GHZ (N up to 80), 1D TFIM N = 50, triangular Heisenberg 8×8 | 1D chain, N = 15 (25), hard nearest-neighbor blockade |
| Data | QMC (SSE), 10⁵ photos per point, several temperatures | 10⁴–10⁶ samples in an informationally complete POVM | exact p, 10⁴ photos per Δ, T = 0 |
| Model | graph-net encoder of (Ω, Δ, R_b, β, V) + 3-block transformer decoder, 66,562 parameters | RBM and a 3-layer GRU RNN (hidden 100) | decoder-only transformer, Δ added to every position, 50k–100k parameters |
| Scored by | energy, ⟨σˣ⟩, staggered M vs QMC (no KL, no fidelity) | classical fidelity F_C = Σ√(pq) ≥ 0.999 at 10⁶ samples; samples for F_C = 0.99 grow linearly with N | exact KL, F_C and F, observables, all summed over every string |
| Unseen parameters | Δ between training points only (interpolation); fails at high T (not a positive pure state) and at larger lattices | none | a whole Δ window across the transition, plus extrapolation |

Changes to the plan from this:
- **Δ_c = 0.654 Ω** for the blockade-only chain (FSS U/w = −1.308, w = Ω/2, U = −Δ).
  With the real 1/r⁶ tail it is about twice that, so 0.654 is the number to compare
  with, not RydbergGPT's 1.1 (2D) or Keesling's 1.4.
- Open edges with odd N pin the same pattern at both ends. There is no ground-state
  degeneracy, and finite-size crossings drift with N. So Step 1 brackets Δ_c from
  crossings that drift toward it from both sides, and does not trust a single pair.
- Report F_C (their convention) and F = F_C² (ours); 0.99 for F_C is 0.98 for F.
  Average over checkpoints or seeds, as they average over 30 checkpoints.
- RydbergGPT's size (66k parameters, width 32, 3 blocks) matches our plan. They used
  10⁵ photos per point and we use 10⁴. Keep the number equal at every Δ, since they
  saw an imbalance problem when it wasn't.
- Our held-out window is a harder test than anything in RydbergGPT, which only
  interpolated between neighboring training points.
- Neither paper forces the blockade in the model. Keep the plan: report the learned
  violation rate first.

### Step 1 — Exact solver

Run 2026-12-04, `python check1.py`, 190 s (all of it is the phase diagram on a 0.02 grid;
N = 25 ground state alone takes 0.3 s for 196,418 strings).

![phase diagram](figures/step1_phase.png)

**Check 1: pass (6/6).**

| Check | Result | Needed |
|---|---|---|
| 1. basis = F(N+2), N = 5…25 | all equal (1,597 at 15, 196,418 at 25) | equal |
| 2. full 2¹⁰ space with V n n | E₀(V) − E₀(blockade) = −1.45e−1, −1.37e−2, −1.36e−3, −1.36e−4 at V = 10, 10², 10³, 10⁴ | → 0 |
| 3a. Δ = −20 | p(all 0) = 0.9907 | > 0.99 |
| 3b. Δ = +20 | p(1010…101) = 0.9950 | > 0.99 |
| 3c. Ω = 0 | one string with p = 1, the 1010…101 one | one string |
| 4. signs | min ψ = −5e−16 over N = 15, 23 and 11 Δ each | ≥ 0 |
| 5. Δ_c | see the table below | near 0.654 |

| size pair | Binder crossing | N^{1/4}⟨M²⟩ crossing |
|---|---|---|
| 11 / 15 | 0.608 | 0.760 |
| 15 / 19 | 0.622 | 0.705 |
| 19 / 23 | 0.631 | 0.684 |

The Binder crossings rise and the scaled-M² crossings fall as N grows, so they
bracket Δ_c: 0.631 < Δ_c < 0.684, and FSS's 0.654 sits inside. The fidelity
susceptibility peaks at 0.47, 0.51, 0.53, 0.55 for N = 11…23 (drifting up toward it).

What happened on the way:
- The N·gap crossing, the usual test for z = 1, gives no crossing at all. The
  N·(E₁ − E₀) curves only touch near Δ ≈ 0.5 (top right panel). With odd N and open
  ends the ordered state is unique, so the gap stays open on both sides and the curves
  fan out both ways. Dropped as an estimator for this geometry.
- The Binder cumulant also crosses near Δ ≈ −0.3, deep in the disordered phase.
  This is a finite-size artifact (⟨M⟩ ≠ 0 at every Δ because the edges pin the
  pattern), and it is outside the search range 0–2.
- 2(b) shows E₀(V) − E₀(blockade) ≈ −1.36/V, the second-order shift of a virtual
  neighbor pair, as it should.

What it means: the solver is right, and for N = 15 the transition features sit at
Δ ≈ 0.5–0.65 (fidelity peak 0.51, Binder crossings 0.61–0.62). That fixed the Step 2
held-out window at 0.4–0.9. The photo entropy S(Δ) peaks near Δ ≈ 0.25, on the
disordered side, not at Δ_c.

### Step 2 — Make the photos

Run 2026-12-04, `python make_photos.py` (9 s), `python check2.py` (2 s).

Data: N = 15, 54 Δ values (−1 to 4 by 0.1, plus 4.2, 4.5, 5.0), 10,000 training + 2,000
validation photos per Δ, seed 13, all drawn from the exact p. Split:

| Set | Δ values |
|---|---|
| train | 42 values: −1.0…0.3 and 1.0…4.0, minus the held-out points |
| held-out window | 0.4, 0.5, 0.6, 0.7, 0.8, 0.9 (no photos used) |
| held-out points | −0.5, 2.0, 3.0 |
| outside | 4.2, 4.5, 5.0 |

![KL vs number of photos](figures/step2_kl_vs_photos.png)
![photos](figures/step2_photos.png)

**Check 2: pass** (the second version of the check).

| Check | Result | Needed |
|---|---|---|
| KL falls with M | monotonic at Δ = −0.5, 0.6, 3.0 | yes |
| sampled KL vs exact expected KL (20 repeats, 21 points) | worst \|z\| = 2.2 | < 3.5 |

What happened on the way: the first version tested the large-M rule
(seen − 1)/2M and **failed**. At Δ = 3.0 the sampled KL is still 1.55× the rule at
M = 10⁵, and at M = 10⁴ it is 1.5–1.7× at every Δ. The code wasn't wrong. The rule
needs M·p ≫ 1 for every string, and these distributions have long tails of rare
strings, so it only holds at much larger M. The exact expected value (binomial sum
per string) matches the sampled KL at every M and Δ, so the check now uses that.

What it means: at our 10,000 photos per Δ the plain histogram has KL ≈ 0.08 near the
transition and ≈ 0.004 deep in the ordered phase. In the photos (second figure), the
disordered side has scattered 1s with the end atoms more often excited. Near Δ_c you
can see domain walls (a "1001" shifts the pattern), and at Δ = 3 almost every photo
is 1010…101.

### Step 3 — Baselines and scoring

Run 2026-12-04, `python check3.py`, 8 s. Files: `scores.py`, `baselines.py`.

- Histogram: counts + α per allowed string. α is chosen per Δ by the log-likelihood of
  the validation photos (photos only, never the exact p). It came out 1e−6 to 2.
- Product: atom marginals from the photos, plus half a count. It puts mass on strings
  that break the blockade; that is the "leak". KL and fidelity use the leaky q as it
  is. Observables use q renormalized on the allowed strings.

![baselines](figures/step3_baselines.png)

**Check 3: pass.**

| Check | Result | Needed |
|---|---|---|
| 3.1 exact p scored against itself, 54 Δ | max errors: KL 0, F 4e−16, E − E₀ 4e−14, Σ⟨σˣᵢ⟩ (√p formula) − ⟨ψ\|X\|ψ⟩ 1.5e−14 | < 1e−9 |
| 3.2 photo means vs exact ⟨nᵢ⟩ | worst \|z\| = 3.7 over 15 atoms × 54 Δ | < 4.5 |
| 3.2 exact G the product sets to 0 | G(1) = −0.017 / −0.029 / 0.000, G(2) = +0.005 / +0.023 / 0.000 at Δ = −0.5 / 0.6 / 3.0 | ≠ 0 near Δ_c |

| Δ | S exact | histogram KL, F | product KL, F, leak |
|---|---|---|---|
| −1.0 | 4.39 | 0.045, 0.977 | 0.118, 0.897, 0.094 |
| 0.0 | 6.85 | 0.061, 0.969 | 0.692, 0.566, 0.372 |
| 0.5 | 6.36 | 0.067, 0.967 | 0.998, 0.523, 0.370 |
| 0.6 | 5.70 | 0.055, 0.971 | 0.716, 0.667, 0.242 |
| 1.0 | 3.65 | 0.030, 0.983 | 0.122, 0.943, 0.035 |
| 2.0 | 1.67 | 0.013, 0.994 | 0.007, 0.998, 0.001 |
| 4.0 | 0.62 | 0.007, 0.997 | 0.001, 0.999, 0.000 |

What happened on the way:
- The product model first gave NaN for Δ ≥ 1.5: some atom was 1 (or 0) in all 10,000
  photos, so its log was −∞. Fixed by adding half a count.
- With the half count, check 3.2 failed (\|z\| = 5.1). Where an exact ⟨nᵢ⟩ is within
  about 1e−6 of 0 or 1, the sampling error is tiny, so even the 5e−5 shift from the
  half count shows up as a big z. The check is about the photos, so it now tests the
  raw photo means and prints the shift (5.0e−5) separately.
- At Δ = 3.5 the best α sits at the bottom of the grid (1e−6). Every validation photo
  there was already seen in training, so less smoothing is always better. This is
  harmless.

What it means (two surprises against the predictions):
- **The histogram is weaker than expected.** With 10⁴ photos its fidelity is only
  0.967–0.977 on the disordered side and at the transition. So at trained Δ values a
  transformer can beat it by sharing what it learns across neighboring Δ. The
  prediction "fidelity > 0.99" for the model is a real test, not a given.
- **The product model's KL peaks at Δ = 0.4, inside the held-out window**, as
  predicted (largest at the transition, 1.12). But on the ordered side it beats the
  histogram (KL 0.001 vs 0.007 at Δ = 4), because that state is nearly a product
  state. Its leak is 37 % near Δ = 0–0.5: over a third of its probability goes to
  photos the blockade forbids.
- ⟨M²⟩ is a poor score here: both baselines get it right (right panel). KL, fidelity
  and G(r) are the scores that tell models apart.

### Step 4 — Train the transformer

Run 2026-12-04, `python train.py --seed {0,1,2} --epochs 40` (three runs side by side on
MPS, 8 min), then `python check4.py` (48 s). Files: `model.py`, `train.py`.

Model: decoder-only, width 64, 2 blocks, 4 heads, causal mask, start token, Δ through a
2-layer MLP added to every position; 105,601 parameters (a little over the planned
100k). Training: 420,000 photos (42 Δ × 10,000), AdamW lr 1e−3, weight decay 0.01,
batch 512, 500-step warm-up then cosine decay, 40 epochs. The model kept is the last
epoch; the exact p is only logged, never used to choose anything. One epoch: 7 s on
MPS (14 s with three running at once), 32 s on CPU.

![loss curves](figures/step4_loss.png)

**Check 4: pass (9/9).**

| Check | Seed 0 | Seed 1 | Seed 2 | Needed |
|---|---|---|---|---|
| val loss − floor, mean over trained Δ | +0.0010 | +0.0010 | +0.0010 | → 0 (noise ±0.007) |
| exact KL, mean over trained Δ | 0.0003 | 0.0003 | 0.0003 | → 0 |
| min exact KL over all 54 Δ | 1.4e−4 | 1.2e−4 | 1.3e−4 | > 0 |
| Σ q over all 2¹⁵ strings, 4 Δ | 1.000000 ± 1e−6 | same | same | 1 |
| train − val NLL, mean z over 42 Δ | −0.02 | −0.02 | −0.02 | no memorizing (> −2) |

What happened on the way: the MPS run first crashed converting a tensor to float64
(MPS has no float64); fixed by moving it to the CPU first. The val-loss gap (0.0010) is
three times the exact KL (0.0003). That difference is only noise from 2,000 validation
photos per Δ, which is why the exact KL is the score that counts. The summed-q check
was added: it shows the autoregressive product normalizes over all 32,768 strings,
including the 30,971 the blockade forbids.

What it means: KL is still falling at epoch 40 (right panel), so longer training would
help a little. After one epoch the model was already at KL 0.015, below the histogram.

### Step 5 — Trained Δ values

Run 2026-12-04, `python score_models.py` (84 s: every Δ, 3 seeds, 10,000 sampled photos
each; saves `data/scores_N15.npz`), then `python check5.py`.

![KL and fidelity](figures/step5_kl_fidelity.png)
![observables](figures/step5_observables.png)

**Check 5: pass** (all scores averaged over the 3 seeds; the bands show the seed range).

| Δ | model KL | model F | histogram KL, F | product KL, F | model energy error |
|---|---|---|---|---|---|
| −1.0 | 0.0002 | 0.9999 | 0.045, 0.977 | 0.119, 0.897 | 8.8e−5 |
| −0.1 | 0.0004 | 0.9998 | 0.062, 0.968 | 0.582, 0.616 | 7.8e−5 |
| 0.3 | 0.0018 | 0.9991 | 0.062, 0.969 | 1.075, 0.448 | 2.9e−4 |
| 1.0 | 0.0008 | 0.9996 | 0.030, 0.983 | 0.122, 0.943 | 7.2e−5 |
| 2.2 | 0.0002 | 0.9999 | 0.011, 0.996 | 0.005, 0.998 | 7.0e−6 |
| 3.9 | 0.0001 | 0.9999 | 0.007, 0.997 | 0.001, 0.9995 | 3.6e−6 |

Over all 42 trained Δ: model KL mean 0.0003 (histogram 0.026, product 0.159). The model
beats both baselines at 42/42 Δ. Worst F = 0.9991 (F_C = 0.9995), at Δ = 0.3, next to the
held-out window. Energy error ≤ 2.9e−4, blockade-breaking samples ≤ 3e−4 (mean 5e−5),
leak ≤ 9e−5.

Predictions vs results:

| Prediction | Result |
|---|---|
| KL largest at the transition | yes: largest at 0.3 and 1.0, the trained Δ on either side of the window |
| violations < 0.1 % | yes, ≤ 0.03 % |
| F > 0.99 | yes, ≥ 0.9991 at every trained Δ |
| energy within about 1 % | much better: ≤ 0.03 % (the histogram is off by up to 5 %, the product by up to 4 %) |

What happened on the way: the first plots drew the model's line straight across the
held-out window and swapped the baseline colors between panels. Fixed by putting NaN at
untrained Δ and giving each method a fixed color. The energy panel is on a log scale,
because on a linear one the model's error can't be seen.

What it means: trained on the same 10,000 photos per Δ, the transformer beats the
histogram of those photos by a factor of about 90 in KL (87, ratio of the means). It does this by sharing what
it learns across Δ and across positions in the chain. The energy and ⟨σˣ⟩ come from
ψ = √q, which no part of training saw, so they are a real out-of-sample test. The
histogram does worst there, because √q of a noisy histogram puts the wrong weight on
rare strings.

### Step 6 — Held-out Δ

**First part, run 2026-12-04, `python check6.py` (25 s).** The same three models, no
retraining, evaluated on a fine 0.05 grid from −1 to 5. The baselines use photos only
from trained Δ: the product with each atom's marginal interpolated linearly in Δ, and
the histogram of the nearest trained Δ.

![held-out Delta](figures/step6_heldout.png)

| set | Δ | model KL (3 seeds) | model F | interp. product KL, F | nearest histogram KL, F | model energy error |
|---|---|---|---|---|---|---|
| point | −0.5 | 0.0002 | 0.9999 | 0.285, 0.778 | 0.063, 0.971 | 5e−5 |
| window | 0.4 | 0.0053 | 0.9973 | 1.129, 0.442 | 0.156, 0.924 | 5e−4 |
| window | 0.5 | 0.0141 | 0.9928 | 1.058, 0.464 | 0.451, 0.796 | 1.0e−3 |
| window | 0.6 | **0.0193** | **0.9898** | 0.896, 0.510 | 0.929, 0.614 | 1.3e−3 |
| window | 0.7 | 0.0126 | 0.9932 | 0.701, 0.581 | 0.338, 0.872 | 9e−4 |
| window | 0.8 | 0.0051 | 0.9973 | 0.488, 0.680 | 0.141, 0.943 | 4e−4 |
| window | 0.9 | 0.0018 | 0.9990 | 0.278, 0.806 | 0.055, 0.976 | 1.7e−4 |
| point | 2.0 | 0.0002 | 0.9999 | 0.007, 0.997 | 0.013, 0.992 | 1e−5 |
| point | 3.0 | 0.0002 | 0.9999 | 0.0014, 0.9992 | 0.006, 0.997 | 6e−6 |
| outside | 4.2 | 0.0002 | 0.9999 | 0.0011, 0.9993 | 0.007, 0.997 | 6e−6 |
| outside | 4.5 | 0.0007 (0.0001–0.0017) | 0.9996 | 0.003, 0.998 | 0.007, 0.996 | 4e−5 |
| outside | 5.0 | 0.0125 (0.0012–0.0351) | 0.9885 | 0.0085, 0.995 | 0.012, 0.993 | 1.4e−3 |

What it means:
- **Across the transition, with no photos from Δ = 0.35 to 0.95, the model's KL peaks
  at 0.019 (F = 0.990) at Δ = 0.6**, right where the N = 15 transition sits (Step 1),
  and falls back to the trained-Δ level by 1.0. That is 30–50× better than either
  baseline in the window, and even its worst held-out Δ beats the histogram at the
  trained Δ on the disordered side (0.06).
- The prediction "KL clearly worse in the window" held (60× the trained-Δ level), but
  "the model has to guess the shape of the change" turned out to be largely possible.
  The zoom on ⟨M²⟩ shows how it misses: its curve sits slightly below the exact one
  inside the window. It guesses a transition a little later or broader than the real
  one.
- Held-out single points (−0.5, 2.0, 3.0) are as good as trained Δ, as predicted
  (smooth interpolation).
- Extrapolation fails as predicted, and the seeds disagree. Up to 4.5 the model is
  fine. At 5.0 the KL spread is 0.001–0.035 across seeds, and the interpolated product
  (held at its Δ = 4 marginals) beats it.

**Second part, run 2026-12-06.** `./run_windows.sh 0.2 1.0` (3 seeds × 40 epochs per
window, one window at a time, 9 + 8 min), then `python check6b.py` (17 s). `train.py`
got a `--window LO HI` option: photo Δ values in [LO, HI] are dropped, the rest of the
original window is used for training. The "gap" below is the distance between the
nearest trained Δ on either side.

![gap width](figures/step6b_widths.png)

**Check 6b: done.**

| no photos at | gap | worst model KL in the gap (seed range) | at Δ | F there | interp. product worst KL | trained-Δ KL |
|---|---|---|---|---|---|---|
| 0.5–0.7 | 0.4 | 0.0029 (0.0024–0.0036) | 0.55 | 0.9985 | 1.09 | 0.0004 |
| 0.4–0.9 (Step 4 models) | 0.7 | 0.0193 (0.0182–0.0202) | 0.6 | 0.9898 | 1.13 | 0.0004 |
| 0.2–1.1 | 1.1 | 0.0963 (0.0659–0.1321) | 0.6 | 0.9487 | 1.14 | 0.0004 |

What it means:
- Each +0.35 of gap multiplies the worst KL by about 5–6 (0.003 → 0.019 → 0.096). The
  worst point is always at Δ ≈ 0.55–0.6, the 15-atom transition, wherever the gap
  ends.
- At gap 1.1 the model clearly misses: F = 0.95, and the three seeds disagree by 2×
  (KL 0.066–0.132). Its ⟨M²⟩ curve (right panel) turns on later and more slowly than
  the exact one: with no data from 0.2 to 1.1 it guesses a smoother transition.
- Even at gap 1.1 it is still 10× better than the interpolated product model, whose
  worst KL is about 1.1 for every gap (it cannot represent the correlations at all).
- Away from the gap nothing changes: the trained-Δ KL is 0.0004 for all three.
- Answer to "how wide can the gap be": about 0.7 (in units of Ω) keeps F ≥ 0.99 across
  the transition; at 1.1 the model still has the right shape but is visibly wrong.

### Step 7 — Bigger chain

Run 2026-12-06. `python make_photos.py 25` (36 s; the same Δ grid, split and seed as
N = 15), then `python train.py --N 25 --seed {0,1,2} --epochs 40 --kl_every 20` (three
side by side on MPS, 15 min; exact KL only at epochs 20 and 40, since one pass over all
196,418 strings at 54 Δ takes about 45 s), then `python check7.py` (3.5 min). Same model
size (106,241 parameters; only the position table grew), same 10,000 photos per Δ.

![N = 25](figures/step7_bigN.png)

**Check 7: pass.** The model beats the histogram and the product at 42/42 trained Δ.

| Δ | probability on photos never seen in training | model KL (3 seeds) | model F | histogram KL, F | product KL, F |
|---|---|---|---|---|---|
| −1.0 | 0.21 | 0.0005 | 0.9997 | 0.70, 0.73 | 0.20, 0.83 |
| 0.0 | 0.80 | 0.0010 | 0.9995 | 0.71, 0.70 | 1.19, 0.37 |
| 0.3 | 0.90 | 0.0037 | 0.9981 | 0.40, 0.81 | 2.00, 0.22 |
| 1.0 | 0.09 | 0.0010 | 0.9994 | 0.43, 0.82 | 0.22, 0.91 |
| 2.5 | 0.008 | 0.0002 | 0.9998 | 0.060, 0.977 | 0.004, 0.998 |
| 4.0 | 0.004 | 0.0002 | 0.9998 | 0.033, 0.991 | 0.002, 0.999 |
| window 0.6 (no photos) | – | 0.103 (0.064–0.150) | 0.947 | – | – |
| outside 5.0 | – | 0.047 (0.038–0.058) | 0.964 | – | – |

Means over the 42 trained Δ: model KL 0.0005, histogram 0.31, product 0.28. Worst model
F at trained Δ 0.9981. Energy error ≤ 3.7e−4 at trained Δ, 4.9e−3 at the worst
held-out Δ. Leak ≤ 2.6e−4.

What it means:
- **Counting fails, the model doesn't.** Near Δ = 0.3, 90 % of the exact probability sits
  on photos that never appear among the 10,000 training photos, so the histogram can
  only spread its smoothing over them (F = 0.81). The transformer, with the same
  photos, reaches F = 0.998 there: it has learned rules (blockade, the domain-wall
  structure, how both change with Δ), not a list. Prediction "model wins clearly" held:
  600× smaller mean KL than the histogram.
- **The held-out window is harder at N = 25**: worst KL 0.10 vs 0.019 at N = 15, and
  the seeds disagree more (0.064–0.150). The longer chain has a sharper transition
  (longer correlation length), so the same 0.7-wide gap hides more change. That is the
  finite-size version of "a gap across a critical point is hard".
- At trained Δ the N = 25 model is slightly worse than at N = 15 (KL 0.0005 vs 0.0003)
  with the same size and the same number of photos.

### Step 8 — Entanglement

Run 2026-12-06, `python check8.py` (3.3 min). `entangle.py`: the Schmidt decomposition of
a positive state ψ = √q across each cut. Only allowed left and right halves appear, so
for N = 25 at the middle cut the matrix is 377 × 610 instead of 4,096 × 8,192.

![entanglement](figures/step8_entanglement.png)

**Check 8: pass** (8.1), then a comparison (no pass/fail set in advance).

| Check | Result | Needed |
|---|---|---|
| 8.1 Schmidt code vs plain SVD of the full 2¹⁵ vector, all 14 cuts, Δ = 0.6 | max diff 1.4e−15 | < 1e−10 |
| half-chain S, N = 15, trained Δ | worst \|model − exact\| = 1.2 % of the peak | |
| same, inside the window | 19 % of the peak (on the steep falling side) | |
| half-chain S, N = 25, trained Δ | 1.5 % of the peak | |
| same, inside the window | 21 % of the peak | |
| peak position and height, N = 25 | exact 0.3122 at Δ = 0.5, model 0.3142 at Δ = 0.5 | |
| profile S(cut), N = 25, Δ = 0.5 (no photos) | max error 0.021 (peak 0.314) | |

What it means: the model never saw a phase or an off-diagonal observable, yet the
entanglement of its state √q follows the exact curve. In the window it gets the peak
height right and puts the falling edge about 0.05 too late, the same "transition a
little later" seen in ⟨M²⟩ (Step 6). At Δ = 0.5 with no photos, it even reproduces the
even/odd zigzag of S(cut) across the chain, an open-boundary effect.
(Not done: fitting the Calabrese–Cardy central charge. At N = 25 with pinned ends the
fitted c is 0.54 at Δ = 0.5 but 0.30 at Δ_c = 0.654, so the finite chain is too short
for a fair test.)

### Step 9 — Figures and write-up

The write-up is the portfolio page (https://makotoyzc.github.io/rydberg/, built from the
separate repo `makotoyzc.github.io`). `export_web.py model` writes the seed-0 weights of
both models as base64 float32 JSON; `export_web.py data` writes the page's chart data.
`web/rydberg_model.js` runs the transformer in JavaScript (KV cache, ~1 ms per photo;
`logqAll` walks the tree of allowed prefixes, 1,597 photos in ~170 ms) and
`web/rydberg_exact.js` is a Lanczos ground-state solver.

| Check (node) | Result |
|---|---|
| `test_model.mjs`: JS logits vs PyTorch, 100 photos at 5 Δ | max diff 1.8e−5 in logits, 3.8e−5 in log p |
| same: 2,000 JS samples at Δ = 0.6 | 2 blockade violations (0.1 %) |
| `test_exact.mjs`: JS Lanczos vs numpy at 5 Δ | max diff in p 5e−15, residual < 1e−12, ~30 ms |
| `test_all.mjs`: tree walk vs one-photo scoring; KL, F, energy error vs `check6.py` | identical (KL 0.02018 at Δ = 0.6 in both) |
| `test_schmidt.mjs` (written by Codex 12/7): JS Schmidt code vs `entangle.py`, 4 Δ × 14 cuts | max diff in S 6e−14, in λ² 1e−14; all 14 cuts in 0.8 ms |
| `tracePhoto` (12/7, keeps attention weights for the page) vs `samplePhoto` and `scorePhoto` | same photos for the same random numbers; log p identical |
