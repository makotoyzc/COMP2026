# Results: finding C₆₀ from random atoms

What each step found, with the numbers from the gate scripts. The plan and the
definitions of terms are in [PLAN.md](PLAN.md). Energies are binding energies per atom
(eV/atom, negative = bound) unless stated.

## Summary so far (2026-10-30)

- The carbon tight-binding model works. It puts diamond at 1.539 Å and graphite at
  1.418 Å, with graphite 0.015 eV/atom more stable, as in nature.
- Analytic forces agree with finite differences to 1e−8 eV/Å. One energy+force call
  on 60 atoms takes about 5 ms, so 1000 calls take about 5 s.
- The relaxed C₆₀ has the right shape: two bond lengths (1.458 and 1.396 Å), 12
  pentagons, 20 hexagons, a 1.61 eV HOMO-LUMO gap, 0.40 eV/atom above graphite.
  **E_ref = −6.8575 eV/atom.**
- Relaxation alone cannot find C₆₀. Shake C₆₀ by 0.1 Å and it comes back. Shake it by
  0.3 Å and it lands in a defective cage 0.15 eV/atom higher. Start from random atoms and
  it ends in a tangle of chains 0.85 eV/atom higher. This is the reason for Steps 4–7.

## Step 1: the energy (`gate1.py`)

| Check | Target | Result |
|---|---|---|
| 1. 18 atoms 10 Å apart | binding 0 | 2e−16 eV/atom |
| 2. Diamond minimum | 1.54 ± 0.01 Å | **1.5390 Å**, −7.2413 eV/atom |
| 3. Graphite (one sheet) minimum | 1.42 ± 0.01 Å | **1.4176 Å**, −7.2563 eV/atom |
| 4. Graphite − diamond | within ~0.1 eV/atom | **−0.0150** eV/atom |
| 5. Rotation + translation of a 20-atom cluster | < 1e−10 eV | 8.5e−14 eV |

![binding energy vs bond length](gate1_bulk.png)

k-mesh convergence: diamond 12³ (converged to 2e−7 eV/atom); graphene 48² (to 6e−5
eV/atom; the Dirac cones at K converge slowly).

### Findings about the parameters (checked against the paper, 2026-10-30)

Every parameter in `carbon_tb.py` now matches the text and Tables 1–2 of Xu, Wang, Chan
& Ho (1992). We read the paper through the NEU connection; the PDF is kept outside this
public repo.

**The cutoff tails.** The paper replaces the tail of s(r) by a cubic starting at
r₁ = 2.45 Å and the tail of φ(r) by a cubic starting at **d₁ = 2.57 Å**. Both reach
zero at 2.6 Å. In both cases the coefficients are fixed by matching value and slope at the
start and requiring zero value and slope at 2.6 Å. The code computes them by that rule
and reproduces Table 2: the s(r) tail to 7e−8 and the φ(r) tail to 2e−11. (An earlier
version wrongly started the φ tail at 2.45 Å too and concluded that the remembered
coefficients were wrong. They were right. The effect on every energy in this file is
below 1e−4 eV/atom.)

**The energy zero.** The repulsive energy is Σᵢ f(xᵢ) with f(0) = C₀ = −2.59 eV, so a
free atom in the model has energy 2E_s + 2E_p + C₀ = −1.151 eV. Our binding energies are
measured from that. The paper's Fig. 1 instead plots E_tot/N itself: diamond and graphite
both sit at about −8.4 eV/atom there. Ours are −8.392 (diamond) and −8.407 (graphite)
on that scale, which matches.

**The repulsion turns over.** f(x) is a quartic with C₄ < 0. It peaks at x = 146.5 eV and
falls for larger x, so two atoms pushed close enough together would attract without
limit. This happened in the first run of `demo_relax.py`: C₆₀ shaken by 0.3 Å collapsed
to −10²⁴ eV/atom. Real structures sit at x ≈ 50 eV (diamond 47.4, graphene 52.2, C₆₀
49.3). The code now uses the published f for x ≤ 100 eV and its tangent line beyond.
This changes nothing for real structures and keeps overlapping atoms repelling.

## Step 2: the forces (`gate2.py`)

| Cluster | Pairs < 2.6 Å (in tail) | Atoms with x > 100 | HOMO-LUMO gap | max \|F − F_fd\| | \|Σ F\| |
|---|---|---|---|---|---|
| 10 atoms, min distance 1.2 Å | 27 (5) | 0 | 0.67 eV | 1.1e−8 eV/Å | 6e−15 |
| 10 atoms, min distance 1.2 Å | 15 (1) | 0 | 0.43 eV | 7.6e−9 eV/Å | 4e−16 |
| 24 atoms, min distance 1.2 Å | 62 (5) | 0 | 0.17 eV | 2.6e−8 eV/Å | 4e−15 |
| 12 atoms squeezed, min distance 0.8 Å | 59 (3) | 10 | 0.54 eV | 5.1e−8 eV/Å | 4e−14 |

The target was 1e−6 eV/Å for the finite-difference match (h = 1e−5 Å) and 1e−10 for the
net force. The last row tests the tangent-line branch of f. The net torque on the
24-atom cluster is 4e−14 eV.

**Timing**, one energy+force call on 60 atoms: 5–7 ms (perfect C₆₀, 270 pairs), 4–10 ms
(random 60 atoms). Most of the time goes into diagonalizing the 240×240 matrix.

## Step 3: relaxed C₆₀, the target (`gate3.py`)

Starting from the perfect truncated icosahedron with 1.42 Å edges, L-BFGS converges in 7
iterations to max |F| = 3e−9 eV/Å.

| Check | Target | Result |
|---|---|---|
| 1. Neighbors within 1.6 Å | 3 for every atom, 90 bonds | 3 for every atom, 90 bonds |
| 2. Bond lengths | two, single > double | 60 pentagon edges **1.4576 Å**, 30 hexagon-hexagon edges **1.3962 Å** (spread 1e−11) |
| 3. Rings | 12 pentagons, 20 hexagons | 12 and 20; no 3-, 4-, or 7-rings |
| 4. Energy | a few tenths above graphite | **−6.8575 eV/atom**, 0.399 above graphite |
| 5. HOMO-LUMO gap | open, 1–2 eV | **1.615 eV**; HOMO 5-fold (h_u), LUMO 3-fold (t₁u) |

For comparison, experiment gives bond lengths of about 1.45 and 1.40 Å, and DFT puts
C₆₀ about 0.4 eV/atom above graphite. The degeneracies match the icosahedral labels.
All 60 atoms sit at the same radius, 3.557 Å (spread 1e−12), as they must by symmetry.

## Pictures: what relaxation alone does (`demo_relax.py`)

Three starts, each relaxed with L-BFGS to max |F| < 1e−4 eV/Å:

| Start | Steps | End: E_b | End − E_ref | What it ends as |
|---|---|---|---|---|
| A: C₆₀ shaken by 0.1 Å | 36 | −6.8575 | **0.0000** | C₆₀ again |
| B: C₆₀ shaken by 0.3 Å | 79 | −6.7059 | +0.152 | a defective cage: 12 pentagons but only 18 hexagons, 3 atoms not 3-bonded |
| C: 60 random atoms in a sphere of radius 4.6 Å | 734 | −6.0063 | +0.851 | chains and a few rings: 28 two-bonded atoms, 2 pentagons, 3 hexagons |

![relaxation snapshots](relax_snapshots.png)

Columns: start, a quarter of the way, end, and energy against L-BFGS step. The dashed
line is E_ref. Atoms: green = 2 bonds (chain), blue = 3 (sp², as in graphite and C₆₀),
orange = 4 (sp³, as in diamond). Red bonds lie on a pentagon.

C₆₀ sits in a narrow basin. A 0.3 Å shake is a fifth of a bond length, and it already
lands somewhere else. A random start is hopeless for relaxation alone.

- `relax_random.gif`: run C as a rotating movie.
- `viewer.html`: open in any browser. Drag to rotate, use the slider or Play to step
  through each relaxation, and pick the run from the menu (A, B, C, or the reference C₆₀).

## Step 4: random multistart (`step4_multistart.py`, 6.5 min on 18 cores)

### A. The C₂₀ isomers, compared with Deaven & Ho

Built directly and relaxed: the monocyclic ring, the bowl (the corannulene skeleton,
one pentagon ringed by five hexagons, cut out of our C₆₀), and the dodecahedral cage.

| C₂₀ isomer | E_b (ours) | ours − bowl | D&H − bowl | D&H energy − our E_tot/N |
|---|---|---|---|---|
| bowl ("polycyclic cap" in D&H) | −6.1361 | 0 | 0 | −1.384 |
| cage | −6.0735 | +0.0625 | +0.058 | −1.389 |
| ring | −5.9730 | +0.1631 | +0.168 | −1.379 |

- The order (bowl < cage < ring) and the gaps agree with D&H to 0.005 eV/atom.
- Their energies are ours shifted by the same −1.38 eV/atom for all three. So D&H used
  the same model with a different energy zero, and all our comparisons use differences.
- C₂₀ bowl − C₆₀ = +0.721 eV/atom. D&H's numbers give −8.671 − (−9.39) ≈ +0.72, where
  −9.39 is read off their Fig. 1.
- **The ring is a Peierls chain.** Started as a perfect circle it stays there, at a
  saddle point, 0.025 eV/atom higher. A small kick lets it dimerize: bonds alternate
  1.270 / 1.349 Å and the HOMO-LUMO gap opens from 0.11 to 0.61 eV. Only the dimerized
  ring matches D&H.

### B. 1000 random starts for each N = 10…24 (15,000 relaxations, 175 s)

Random atoms in a sphere of radius 1.25 N^{1/3} Å, no two closer than 1.2 Å, each
relaxed to max |F| < 1e−3 eV/Å. All 15,000 converged.

| N | best E_b | best is a | found by | distinct minima | calls per start | first 500 starts miss the best by |
|---|---|---|---|---|---|---|
| 10 | −5.868 | ring | 0.9% | 181 | 134 | 0 |
| 12 | −5.780 | ring + tail | 0.9% | 324 | 182 | 0 |
| 14 | −5.968 | ring | 0.3% | 414 | 248 | 0 |
| 16 | −5.898 | ring + tail | 0.6% | 471 | 307 | 0 |
| 18 | −6.003 | ring | 0.1% | 473 | 378 | +0.101 |
| 20 | −5.948 | ring + tail | 0.3% | 469 | 440 | +0.036 |
| 22 | −5.930 | ring + tails | 0.1% | 471 | 500 | 0 |
| 24 | −5.999 | planar | 0.1% | 435 | 551 | 0 |

The odd N are in `step4_log.txt`. "Distinct minima" counts energies that differ by more
than 1e−3 eV/atom.

![best structure per N](step4_gallery.png)

![where random relaxations end](step4_landscape.png)

**Gate 4 fails, and that is the finding.** The gate asked that the best structure be
stable when the number of starts doubles. For most N the best was found once or a few
times in 1000 starts, and at N = 18, 19, 20, 23 the second 500 starts found something
lower. So multistart has not converged for any N above about 11.

At C₂₀ it fails outright: 0 of 1000 starts reach the bowl, the cage, *or even the ring*.
The best random result (−5.948) is above all three. Almost every start ends in a chain, a
ring with tails, a ragged sheet, or separate pieces: 26–44% of starts break apart.

### C. 720 random starts for C₆₀ (208 s)

| | |
|---|---|
| best of 720 | −6.0973 eV/atom, **0.760 above E_ref**: 3 pentagons, 4 hexagons, 30 two-bonded atoms |
| median | −5.894 eV/atom |
| within 0.01 of E_ref | 0 of 720 |
| calls per start | 885 |
| classes | bowl-like 246, contains sp³ atoms 307, fragments 166, planar 1 |

Random multistart is nowhere near C₆₀. This is the baseline that annealing (Step 5) and
the GA (Step 6) have to beat.

## Step 5: simulated annealing (`step5_anneal.py`)

Molecular dynamics with the temperature lowered linearly from 4000 K to 0, then an
L-BFGS relaxation. Each run starts from random atoms, lightly relaxed. Cost counts every
MD step as one energy+force call, plus the relaxations.

### C₂₀ (36 runs per schedule, 114 s on 18 cores, 2026-12-16)

| MD steps | calls per run | best | median | reached the bowl | reached the ring | what the runs end as |
|---|---|---|---|---|---|---|
| 2,000 | 2,649 | −6.0026 | −5.8079 | 0 | 0 | 16 flat pieces, 12 chains, 5 fragments, 3 curved pieces |
| 6,000 | 6,583 | −5.9730 | −5.8871 | 0 | 2 | 22 flat pieces, 9 chains, 2 rings, 2 curved pieces, 1 fragments |
| 20,000 | 20,484 | −5.9730 | −5.9484 | 0 | 14 | 18 flat pieces, 14 rings, 3 chains, 1 curved piece |
| 60,000 | 60,449 | −5.9730 | −5.9730 | 0 | 20 | 20 rings, 16 rings with a tail |

"Curved piece" is the classifier's "bowl" class: any curved sheet. None of them is the
bowl isomer; the closest is 0.25 eV/atom above it.

**Gate 5 (C₂₀) fails: no anneal found the bowl (−6.1361).** The slower the cooling, the
more runs end as the 20-atom ring: −5.9730 eV/atom, 0.163 above the bowl, the same
dimerized ring as in Step 4 (gap 0.61 eV). At 60,000 steps every run is either that ring
or a ring with a short tail (−5.9484: 18 two-bonded atoms, one loose end, one junction).

What annealing does beat: random multistart never reached even the ring in 1000 starts
(its best was −5.948). Annealing reaches the ring at about 53,000 calls per success at
20,000 steps (14 of 36) and 109,000 at 60,000 steps (20 of 36).

Likely reason (not checked here): annealing ends in the structure that is most stable at
the temperature where the cluster freezes, not at 0 K. A ring is floppy, so it has more
vibrational entropy than the bowl, and at a few thousand kelvin that can outweigh its
0.163 eV/atom energy cost. Turning a ring into a bowl means making many bonds at once,
which does not happen in picoseconds once the cluster is cool.

### C₆₀ (18 runs per schedule, 811 s on 18 cores, 2026-12-16)

The 300,000-step schedule was not run (it alone was most of the original 45 min).

| MD steps | calls per run | best above C₆₀ | median above C₆₀ | closed cages | 2-bonded atoms (median) | 5 / 6 / 7-rings (median) |
|---|---|---|---|---|---|---|
| 10,000 | 11,637 | +0.676 | +0.777 | 0 | 44 | 2 / 1 / 0 |
| 30,000 | 31,029 | +0.438 | +0.651 | 0 | 33 | 3 / 4 / 1 |
| 100,000 | 100,845 | +0.383 | +0.524 | 0 | 28 | 5 / 7 / 1 |
| multistart (Step 4, 720 starts) | 885 | +0.760 | +0.963 | 0 | | |

(eV/atom above E_ref. The classifier calls 53 of the 54 end structures "bowl", i.e.
curved, but most are chain-rich networks: at 100,000 steps the median run still has 28 of
its 60 atoms in chains.)

![annealing results](step5_anneal.png)

Black dots: random multistart, one relaxation each. Dashed red: the target.

**Gate 5 (C₆₀): no anneal found C₆₀ or any closed cage.** The best run, at 100,000 steps,
ends 0.383 eV/atom above C₆₀, half of multistart's best gap (0.760). It is an open curved
sheet with chains along its edges: 42 three-bonded and 18 two-bonded atoms, 6 pentagons,
13 hexagons, 3 heptagons, gap 0.42 eV.

- Each roughly 3× longer anneal lowers the median by about 0.13 eV/atom (0.777, 0.651,
  0.524). If that trend held, reaching C₆₀ would take about 10 million MD steps per run.
  That is a straight-line guess, and the C₂₀ result says the trend can stall instead.
- **Against the GA** (full comparison in Step 7): at about 100,000 calls, the cost of one
  long anneal, the two are level. The GA keeps improving and closes cages; annealing does
  not. Annealing spent 2.58 million calls in total and found no cage.

`step5_anneal.gif` shows the first 100,000-step run (MD frames every 200 steps, then the
final relaxation). `viewer_step5.html` has that MD path plus the best structure of every
schedule, for both sizes.

## Step 6: the genetic algorithm (`ga.py`, `step6_ga.py`)

Deaven & Ho's settings: population p = 4, parents chosen with weight exp(−E/T) at
T = 0.2 eV/atom, cut-and-splice, every child relaxed (L-BFGS to 1e−3 eV/Å), no two
members within δE = 0.01 eV/atom, no mutation. 18 children relax at a time.

### The GA finds C₆₀ from random atoms

Seed 1: **C₆₀ after 4536 matings** (D&H: "roughly 5000"), 386,000 energy+force calls,
124 s on 18 cores. The final cluster is E_ref to 1e−5 eV/atom, with 12 pentagons, 20
hexagons, and a 1.615 eV gap. Random multistart used 637,000 calls and got no closer than
0.76 eV/atom.

![best cluster each time it improved](step6_C60_folding.png)

The path is the same as in D&H's Fig. 1:
- **Matings 0–500:** a fast drop through tangled, half-open cages with 7-rings.
- **By mating 1064:** a closed cage with the right counts, 12 pentagons and 20 hexagons,
  but with 3 pairs of pentagons sharing an edge. It is 0.042 eV/atom above C₆₀; D&H's
  structure (c) is this kind of cage.
- **Mating 1766:** 2 fused pentagon pairs, 0.0235 eV/atom above.
- **Matings 1766–4536:** an "end game" that removes the last two fusions, leaving every
  pentagon surrounded by hexagons. This is the *isolated-pentagon rule* of fullerene
  chemistry, found here by the optimizer. Each fused pair costs about
  0.0235 × 60 / 2 ≈ 0.7 eV.

| mating | above C₆₀ (eV/atom) | 5 / 6 / 7-rings | fused pentagon pairs | 3-bonded atoms |
|---|---|---|---|---|
| 424 | +0.201 | 15 / 13 / 3 | 12 | 57 |
| 664 | +0.108 | 14 / 16 / 2 | 9 | 60 |
| 1064 | +0.042 | 12 / 20 / 0 | 3 | 60 |
| 1766 | +0.024 | 12 / 20 / 0 | 2 | 60 |
| 4536 | 0.000 | 12 / 20 / 0 | 0 | 60 |

`step6_C60_folding.gif` and `viewer_step6_C60.html` show the 22 improvements.

![population energy vs matings](step6_C60_energy.png)

### Five ecologies (seeds 2–5 added 2026-12-16, 33 min on 18 cores)

| seed | found C₆₀ | matings | calls | best above C₆₀ | best structure | time |
|---|---|---|---|---|---|---|
| 1 | yes | 4,536 | 385,836 | 0 | C₆₀ | 124 s |
| 2 | no | 6,000 | 2,868,391 | +0.360 | open sheet: 6 pentagons, 8 hexagons, 7 heptagons, 20 edge atoms | 908 s |
| 3 | no | 6,000 | 1,533,846 | +0.0355 | closed cage, 12 pentagons and 20 hexagons, 3 fused pentagon pairs | 479 s |
| 4 | yes | 4,244 | 527,210 | 0 | C₆₀ | 163 s |
| 5 | yes | 5,337 | 1,429,947 | 0 | C₆₀ | 419 s |

**Gate 6 passes: 3 of 5 ecologies found C₆₀** within 6,000 matings. The two failures are
the two traps already seen in seed 1's path:

- **Seed 3 is stuck in the end game.** It closed a cage with the right ring counts, but 3
  pairs of pentagons share an edge, 0.0355 eV/atom above C₆₀. Seed 1 passed through a
  similar cage at mating 1,064 (0.042). Removing a fusion needs a child that changes a few
  bonds in exactly the right place.
- **Seed 2 never closed a cage.** Its best is an open curved sheet, like the failed
  "aligned" run below.
- Equal matings is not equal cost: relaxing a child took 84 calls on average in seed 1 but
  478 in seed 2. Step 7 therefore compares methods by calls.

### What we got wrong first: the parents must be turned independently

The first version cut both parents with the same plane *in their own coordinates*. Run
with the same seed and settings, it never closed a cage: after 6000 matings its best was
an open, curved graphitic sheet with 18 dangling edge atoms, 0.33 eV/atom above C₆₀
(orange curve above; files in `ga_runs/aligned_*`).

The reason is that children inherit their parents' coordinates. After a few generations
every member is a bowl facing the same way, and gluing the top of one aligned bowl to the
bottom of another gives a bowl again. D&H cut with "a random plane passing through the
center of mass of *each* parent". Once each parent is turned to its own random
orientation before the cut, two half-bowls can meet rim to rim, and the cage closes within
about 100 matings. This one change is the difference between failing and finding C₆₀.

A second bug from the first try is also worth recording. We had let a child replace the
*highest* member within δE of it. Copies of the best member (the same structure, lower by
rounding noise, 1e−7) then replaced the other members one by one, until all four were the
same cluster and the search stopped. Now only the nearest-energy twin can be replaced.

## Step 7: the three searches at equal cost (`step7_compare.py`)

![comparison at equal cost](step7_compare.png)

Left: the chance of having found C₆₀ within a budget of energy+force calls. Right: the best
energy so far against calls spent (GA: one line per ecology).

| method | runs | calls spent | found C₆₀ | best above C₆₀ (eV/atom) |
|---|---|---|---|---|
| random multistart | 720 starts | 636,857 | 0 | +0.760 |
| annealing, 10k / 30k / 100k MD steps | 18 each | 2.58 million | 0 | +0.383 |
| genetic algorithm | 5 ecologies | 6.75 million | 3 | 0 |

- **Up to about 100,000 calls the three are close.** At that cost, the GA ecologies are
  0.27–0.78 eV/atom above C₆₀, single long anneals 0.38–0.76, and multistart's best 0.79 (it reaches 0.76 only after 236,000 calls).
- **After that only the GA keeps going down.** Each ecology passed the best of all 54
  anneals at between 86,000 and 1.6 million calls (median 456,000).
- **At the budget of the 18 longest anneals together (1.8 million calls)**, 3 of 5 GA
  ecologies had found C₆₀, a fourth was a closed cage 0.036 above it, and the worst
  (seed 2, 0.372) was level with the best anneal (0.383).
- The flat zero lines on the left are measured zeros, not proven ones: 0 successes in 18
  anneals only says the rate is probably below about 15 % per run (95 % bound), and 0 in
  720 multistarts below about 0.4 %.

This is Deaven & Ho's point, reproduced at equal cost: plain relaxation and annealing stall
in open or chain-rich structures, and cut-and-splice crossover is what closes the cage.

## Step 9: how good is the energy model? (2026-12-17)

Every search above trusts the 1992 tight-binding model. Here I test it four ways: near
C₆₀ (vibrations, levels, bond lengths), on the energy order of nine isomers against two
better methods, and with an electronic temperature in the search itself.

### A. Near C₆₀ the model is good (`model_vibrations.py`, `model_levels.py`)

![C60 vibrations against experiment](model_vibrations.png)

- **Symmetry is right.** The Hessian gives 174 vibrations in 46 distinct frequencies, with
  exactly the icosahedral labels group theory predicts: 2Ag 3T1g 4T2g 6Gg 8Hg 1Au 4T1u
  5T2u 6Gu 7Hu.
- **Frequencies are within 6 % on average.** Of the 14 modes you can measure (4 IR, 10
  Raman), the mean error is 5.7 %. The errors have a pattern: the four highest modes, the
  C=C bond stretches at 1430–1580 cm⁻¹, come out 5–10 % too stiff (Ag(2): 1607 vs 1470);
  the two lowest, where the whole cage squashes, 10–13 % too soft (Hg(1): 237 vs 273).
  The eight in between are within 8 %, six of them within 4 %.

| mode | TB (cm⁻¹) | experiment | error |
|---|---|---|---|
| Hg(1) | 237 | 273 | −13.2 % |
| Hg(2) | 393 | 437 | −10.1 % |
| T1u(1) | 486 | 527 | −7.8 % |
| Ag(1) | 508 | 496 | +2.3 % |
| T1u(2) | 600 | 576 | +4.2 % |
| Hg(3) | 691 | 710 | −2.6 % |
| Hg(4) | 784 | 774 | +1.3 % |
| Hg(5) | 1133 | 1099 | +3.1 % |
| T1u(3) | 1199 | 1183 | +1.3 % |
| Hg(6) | 1271 | 1250 | +1.7 % |
| Hg(7) | 1536 | 1428 | +7.6 % |
| T1u(4) | 1570 | 1429 | +9.9 % |
| Ag(2) | 1607 | 1470 | +9.3 % |
| Hg(8) | 1651 | 1575 | +4.8 % |

  Experiment: IR from Krätschmer et al. (1990) and Bethune et al. (1991), Raman from
  Bethune et al. (1991).
- **Bond lengths are within 0.005 Å.** TB gives 1.396 Å (bonds between two hexagons) and
  1.458 Å (pentagon edges); gas-phase electron diffraction gives 1.401 and 1.458 Å.
  GFN2-xTB does worse here: 1.388 and 1.441 Å.
- **The levels come in the right order.** The highest filled level is five-fold (h_u), the
  lowest empty one three-fold (t_1u), then t_1g, as in Hückel theory and experiment. The
  gap is 1.615 eV. The orbitals next to the gap are 95–98 % p orbitals pointing along the
  radius: the π electrons of the cage.

### B. Isomer energies: three models side by side (`model_isomers.py`, `model_xtb.py`, `model_dft.py`)

Energy of each structure relative to the C₂₀ cage or the C₆₀ Ih cage, in eV per cluster.
Each method's own relaxed structure, except where noted.

| structure | our TB | GFN2-xTB | PBE (DFT) |
|---|---|---|---|
| C₂₀ ring | +2.10 | +0.37 | −0.12 |
| C₂₀ bowl | **−1.16** | **−0.24** | **−0.33** |
| C₂₀ cage | 0 | 0 | 0 |
| C₆₀ Ih | **0** | **0** | **0** |
| C₆₀ Stone–Wales (one bond turned 90°) | +1.41 | +1.61 | +1.59 |
| C₆₀ GA seed 3 (cage, 3 fused pentagon pairs) | +2.13 | +2.41 | +2.37 |
| C₆₀ GA seed 2 (open sheet, 20 edge atoms) | +21.6 | +28.1 | — |
| C₆₀ best anneal (open bowl, 18 edge atoms) | +23.0 | +28.7 | — |
| C₆₀ best random relaxation | +45.6 | +50.1 | — |

PBE: C₂₀ relaxed in PBE/def2-SVP, energies in the larger def2-TZVP basis. C₆₀: PBE/def2-SVP
single points at the TB geometries. DFT on the three open C₆₀ structures was stopped: the
self-consistent field for the first one (GA seed 2) had not converged after 6 min even with
smearing (model_dft_log.txt), so all three were skipped.

- **C₆₀ is the lowest structure in all three models**, and the cages come in the same
  order. So the target of the search does not depend on the model.
- **On the defective cages, TB is 11–12 % low.** GFN2-xTB and PBE agree with each other
  to 0.04 eV, and both put the Stone–Wales defect about 0.2 eV higher than TB and the
  fused-pentagon cage about 0.25 eV higher. The GA's end game (removing the last fused pentagon
  pairs) is therefore a little flatter in our model than in a better one.
- **On open structures, TB is 4.5–6.5 eV too kind.** The two open sheets, with 20 and 18
  two-bonded edge atoms, come out about 0.3 eV per edge atom too cheap (6.5 eV / 20 and
  5.7 eV / 18). In a better model the traps the searches fell into sit even higher above
  C₆₀, so C₆₀ stands out more.
- **GFN2-xTB keeps the structures.** From our geometries it moved the cages by 0.03–0.04 Å
  and the open ones by 0.1–0.5 Å; bonding stayed the same except in the random cluster,
  which gained a 3-ring, a 4-ring and one pentagon.

### C. C₂₀ has no settled answer, even in DFT

C₂₀ at the PBE geometries, def2-TZVP basis, eV relative to the cage:

| | LDA | PBE | r2SCAN | B3LYP | PBE0 | our TB | GFN2-xTB |
|---|---|---|---|---|---|---|---|
| ring | +3.25 | −0.12 | −0.03 | **−2.33** | +1.09 | +2.10 | +0.37 |
| bowl | +1.13 | **−0.33** | **−0.49** | −1.70 | **−0.08** | **−1.16** | **−0.24** |
| cage | **0** | 0 | 0 | 0 | 0 | 0 | 0 |

- **Each of the three structures wins with some functional.** LDA picks the cage, PBE,
  r2SCAN and PBE0 the bowl, B3LYP the ring. The spread is over 5 eV. The literature reports
  the same split: B3LYP favors the ring while PBE0 and the most careful calculations
  (CCSD(T), diffusion Monte Carlo) mostly favor the bowl, and even those have disagreed.
  Sources: An et al., [UNL Chemistry faculty series](https://digitalcommons.unl.edu/chemzeng/20)
  (B3LYP ring, PBE1PBE = PBE0 bowl, CCSD(T) bowl); Grossman, Mitas and Raghavachari,
  [arXiv:chem-ph/9409001](https://arxiv.org/abs/chem-ph/9409001) (diffusion Monte Carlo).
- **The basis matters as much as the functional.** In the small def2-SVP basis, PBE puts the
  cage lowest (ring +0.84, bowl +0.26 eV); in def2-TZVP the bowl wins. A small basis favors
  the compact cage.
- **Our TB agrees with the majority on the order (bowl first), not on the size.** It puts
  the ring 3.3 eV above the bowl. The other methods give 0.2–1.2 eV, except LDA (2.1 eV) and
  B3LYP (ring 0.6 eV below the bowl).
- **A likely reason for Step 5** (not tested here): annealing kept ending in the ring
  although our model makes it 3.3 eV more expensive than the bowl. A ring is floppy, so it
  wins on entropy while the cluster is hot, and slow cooling does not undo that.
- **What I checked, and what I did not.** All 15 runs converged as closed-shell solutions
  without smearing. A stability test (could an open-shell solution lie lower?) on the two
  hybrid outliers was stopped after 10 min, so the B3LYP and PBE0 numbers rest on matching
  the published split, not on that test.

### D. Cost

One energy + forces call on C₆₀ (2 threads): our TB 5.6 ms, GFN2-xTB 45 ms (8×). One PBE/
def2-SVP energy without forces: 77 s on 18 threads. The GA's 386,000 calls for seed 1 would
take 36 min in TB (at 5.6 ms per call), about 5 h in GFN2-xTB, and about a year of energies alone
in DFT on 18 threads. That is why the search has to run in a cheap model.

### E. An electronic temperature does not fix the search (`model_smearing.py`, 397 s on 18 cores)

With whole-number occupations (kT = 0) the energy has a kink wherever the HOMO–LUMO gap
closes, and the forces there are not quite its slope. Open, chain-heavy clusters often
have no gap: **47 % of the random C₆₀ starts had a gap under 0.05 eV.** Fermi–Dirac
occupations at kT > 0 smooth the kink, and the forces are exact everywhere (they match
finite differences to 3e−8 eV/Å). Test: the same 360 random starts relaxed at kT = 0, 0.1
and 0.3 eV, each run at kT > 0 then finished at kT = 0, so every final energy is the plain
model's.

| kT (eV) | median above C₆₀ (eV/atom) | best above C₆₀ | line-search failures | calls (median) |
|---|---|---|---|---|
| 0 | +0.960 | +0.771 | 0 of 360 | 799 |
| 0.1 | +0.957 | +0.752 | 0 of 360 | 998 |
| 0.3 | +0.935 | +0.719 | 0 of 360 | 1032 |

- **The kink never caused a failure.** L-BFGS never stopped on a failed line search, even
  at kT = 0 with half the starts gapless. The worry under Open items did not happen.
- **kT = 0.1 eV changes nothing** (lower than the same start at kT = 0 in 185 runs, higher
  in 170; sign test p = 0.46).
- **kT = 0.3 eV helps a little.** It ends lower in 227 of 360 runs (p = 8e−7), by 0.026
  eV/atom at the median, with fewer runs broken into fragments (45 vs 66). It costs 29 %
  more calls. The gain is small next to the 0.72–0.96 eV/atom still left to C₆₀, so
  smearing is not what the search needs; crossover is (Step 7).

### What this means for the project

- **The searches found the right target.** C₆₀ Ih is the lowest structure in all three
  models, and the cages come in the same order. The GA's success does not depend on a flaw
  of the 1992 model.
- **The model is too soft in two places**: cage defects (11–12 % low) and dangling edges
  (about 0.3 eV per edge atom). Both make wrong structures look better than they are, so a
  better model would make C₆₀ easier to pick out, not harder.
- **What would help, cheapest first:** (1) re-rank the final few candidates of each search
  in GFN2-xTB (17 s for all nine here); (2) if the search itself needs a better model,
  GFN2-xTB costs 8× more per call, so one GA ecology would take hours instead of minutes;
  (3) Fermi smearing is not needed. For C₂₀, no affordable method settles the order, so the
  C₂₀ results above should be read as "what this model says".

## Not yet done (as of 2026-12-17)

- D&H's C₂₀ test (mutation rate μ = 0 vs 0.05) has not been run.
- Step 8 is done: the page is live at https://makotoyzc.github.io/fullerene/ (2026-12-16).
  The Step 9 results are exported (`web/model_*.json`) but not yet on the page.
- DFT on the three open C₆₀ structures, and a stability test of the hybrid C₂₀ runs, were
  stopped for time (Step 9).

## Open items

- ~~Forces assume an open HOMO-LUMO gap; the fix would be Fermi smearing.~~ Tested in
  Step 9E: no line-search failures even at kT = 0, and smearing gains little.
