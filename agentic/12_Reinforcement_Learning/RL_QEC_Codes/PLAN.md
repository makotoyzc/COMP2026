# Can Reinforcement Learning Discover Quantum Error-Correcting Codes?

Week 12 agentic, Reinforcement Learning. Tuesday 2026-11-24 (no class Friday: Thanksgiving).

A small, fully checkable version of Olle, Zen, Puviani & Marquardt, *Simultaneous
discovery of quantum error correction codes and encoders with a noise-aware
reinforcement learning agent* ([arXiv:2311.04750](https://arxiv.org/abs/2311.04750)).
Background: Bukov & Marquardt, *Reinforcement Learning for Quantum Technology*
([arXiv:2601.18953](https://arxiv.org/abs/2601.18953), review, Jan 2026).

This file has three parts: the plan, an explanation section (what the physics and
the RL mean), and an update after each step with its plot (at the bottom).

## Status

| Step | What | Check | Status |
|---|---|---|---|
| 0 | Read the paper (sub-agents) | differences table filled | **done 11/24** |
| 1 | Pauli strings as bits, gates as bit moves | bit rules = dense matrices | **pass 11/24** |
| 2 | Knill-Laflamme score K | known codes score right | **pass 11/24** |
| 3 | Every code for n ≤ 5 (brute force answer key) | count = 315 / 11,475 / 782,595 | **pass 11/24** |
| 4 | Environment + non-RL baselines | env K = kl.py K | **pass 11/24** |
| 5 | RL agent, one noise model | finds a 5-qubit code | **pass 11/24** (with the +1 bonus) |
| 6 | Does RL beat search? | same budget, 10 seeds | **done 11/24**: no |
| 7 | Noise-aware agent | K_agent(η) ≈ K*(η) | **done 12/17**: learns one code for all noise, never the X-side switch; annealing is ~1,000× cheaper (Check 7.4) |
| 8 | Past brute force: n = 6, 7 | found codes pass Step 2 | **pass 12/17**: 59 / 59 codes have d = 3; all are the 5-qubit code padded with spare qubits or other degenerate codes, never Steane |
| 9 | Figures and write-up | page numbers = data | **done 12/17**: live at makotoyzc.github.io/qec/ (8 figures, 4 live) |

Today: Steps 0–5, and 6 if time is left. Stop at every check. Nothing is committed yet.

## The question in one paragraph

A quantum error-correcting code spreads one qubit over n physical qubits, so that
errors can be found and undone without looking at the stored data. Designing codes
is a puzzle: to fix any single-qubit error you need at least 5 qubits (the 5-qubit
code, 1996). Olle et al. hand the puzzle to an RL agent. It builds an encoding
circuit one gate at a time and is rewarded when the code gets better at telling
errors apart. We do the same at n ≤ 5 qubits, where every possible code can be
listed by brute force, so we know the exact best answer the agent has to reach.
Then the real RL question: is the agent better than a plain search (random circuits,
simulated annealing)? The case for RL is a *noise-aware* policy: one trained network
that gives a good code for any noise bias η without searching again. Step 7 tests
whether that is real.

---

## Explanation

### 1. What goes wrong with a qubit

Qubit errors are built from three Pauli operators: X (bit flip, |0⟩ ↔ |1⟩),
Z (phase flip, |1⟩ → −|1⟩), and Y = iXZ (both at once). Any error on one qubit is a
combination of I, X, Y, Z, so a code that fixes those four fixes every single-qubit
error. Two rules make this hard: a qubit can't be copied (no-cloning), and it can't
be looked at without disturbing it.

### 2. The trick: measure parities, not the data

Classical repetition, 0 → 000, fixes one bit flip by majority vote. The quantum
version never reads the bits. It measures *parities* like Z₁Z₂ ("are qubits 1 and 2
the same?"). These products are the **stabilizers**. Every encoded state is left
unchanged by them (eigenvalue +1), so measuring them tells nothing about the stored
qubit. An error that anticommutes with a stabilizer flips that measurement to −1.
The list of flipped stabilizers is the **syndrome**, and it points at the error.

Example: the 3-qubit phase-flip code, stabilizers X₁X₂ and X₂X₃.

| Error | anticommutes with X₁X₂? | with X₂X₃? | syndrome |
|---|---|---|---|
| none | no | no | 00 |
| Z₁ | yes | no | 10 |
| Z₂ | yes | yes | 11 |
| Z₃ | no | yes | 01 |
| X₁ | no | no | 00 ← invisible |

Four syndromes for four Z cases, so every single Z error can be fixed. But X₁ looks
like "no error", and X₁ is not a stabilizer, so it silently changes the stored qubit.
This code only works if X errors never happen.

### 3. Pauli strings are bit strings

A Pauli string on n qubits is 2n bits (x | z): X = (1|0), Z = (0|1), Y = (1|1).
For example XZY is (1 0 1 | 0 1 1). Two Pauli strings commute exactly when

$$\langle (x|z),\,(x'|z') \rangle = x\cdot z' + z\cdot x' \pmod 2 = 0 .$$

A code with one logical qubit on n physical qubits has n − 1 stabilizer generators,
so it is an (n−1) × 2n bit matrix. The 5-qubit code is a 4 × 10 bit matrix. We never
need the 2ⁿ-dimensional state vector. The ± signs of the stabilizers are dropped:
they choose between equivalent code spaces and never change which errors can be fixed.

### 4. Gates move bits around

The encoder uses three gates (Clifford gates). Each maps Pauli strings to Pauli
strings, so on the bit matrix it is just a column operation:

| Gate | X becomes | Z becomes | on the bits |
|---|---|---|---|
| H on qubit i | Z | X | swap columns x_i and z_i |
| S on qubit i | Y | Z | z_i ← z_i + x_i |
| CNOT, control c, target t | X_c → X_cX_t | Z_t → Z_cZ_t | x_t ← x_t + x_c, z_c ← z_c + z_t |

H, S and CNOT generate every Clifford circuit. So starting from the "do nothing" code
(stabilizers Z₂, …, Zₙ: qubit 1 holds the data, the rest sit in |0⟩), they can reach
every stabilizer code on n qubits. That is why the agent's job, "pick the next gate",
can in principle reach any code.

### 5. When can a code fix a set of errors? (Knill-Laflamme)

Take a list of likely errors E₀ = I, E₁, E₂, … . The code can fix all of them exactly
when every pair (a, b) passes one of two tests:

1. **Different syndromes**: E_a and E_b flip different stabilizers, so they can be
   told apart; or
2. **Same syndrome, same effect**: E_a†E_b is itself a stabilizer, so fixing the
   "wrong" one does no harm. A code that uses this is **degenerate**.

The bad case: E_a†E_b commutes with every stabilizer but is not one. Then it is a
**logical operator**. The two errors look identical, and fixing the wrong one flips
the stored qubit. In symbols, with S the stabilizer group and N(S) every Pauli string
that commutes with all of S, the condition is E_a†E_b ∉ N(S) \ S for every pair.
(The general Knill-Laflamme form is ⟨c̄ᵢ|E_a†E_b|c̄ⱼ⟩ = C_ab δᵢⱼ for code words c̄;
for stabilizer codes it reduces to this test.)

**Our score.** Count the bad pairs, each weighted by how likely its two errors are:

$$K(S;\eta) = \sum_{a<b} w_a\, w_b \;\mathbb{1}\!\left[E_a^\dagger E_b \in N(S)\setminus S\right]$$

with E₀ = I (weight w₀ = 1) and each single-qubit X, Y, Z weighted by its probability.
K = 0 means every likely error can be fixed. An error that goes unnoticed (the pair
I, E) costs order p; confusing two errors costs order p². So the score cares most
about the worst failures. This weighting is our own simple choice. The paper uses a
related weighted Knill-Laflamme sum, and Step 0 records the difference.

### 6. Why the smallest code has 5 qubits

Counting: n − 1 stabilizers give 2ⁿ⁻¹ different syndromes. A code that tells apart
"no error" and all 3n single-qubit errors needs

$$2^{\,n-1} \ge 1 + 3n \qquad \text{(quantum Hamming bound)}.$$

n = 4: 8 < 13, too few. n = 5: 16 = 16, a perfect fit, with every syndrome used once.
Degenerate codes could dodge this counting, but the quantum Singleton bound,
n − k ≥ 2(d − 1), still gives n ≥ 5 for one logical qubit at distance 3. Step 3
checks this directly by testing all 11,475 four-qubit codes.

### 7. Biased noise

Many real qubits have far more phase flips than bit flips. The bias is

$$\eta = \frac{p_Z}{p_X + p_Y}, \qquad p_X = p_Y = \frac{p}{2(1+\eta)}, \qquad p_Z = \frac{p\,\eta}{1+\eta}.$$

η = 1/2 is depolarizing noise (p_X = p_Y = p_Z). As η → ∞ only Z errors are left, and
the 3-qubit phase-flip code from section 2 is enough. Cat qubits are engineered for
huge bias for exactly this reason: AWS's 2025 Ocelot chip protects them with a simple
repetition code. So the best code depends on η, and that is what the noise-aware
agent has to learn.

### 8. The RL pieces

Jim's question: what are the state space, action space, episode, reward (and its
scaling), and policy? A board game is the easiest picture. The last column says which
parts the problem gives us and which ones we have to choose. Choosing them well is
most of the RL work in Steps 4 and 5.

| RL word | in a board game | here | given or chosen |
|---|---|---|---|
| state s | the board right now | the current code (bit matrix) + steps left | physics gives the code; we choose how to write it down |
| action a | one legal move | one gate, or STOP | we choose the gate set |
| episode | one game | one circuit, from the empty start to STOP | we choose T_max and when it ends |
| reward r | points for winning | how much the score K dropped | **our main design choice** |
| policy π(a∣s) | the player's strategy | a neural net: state in, gate probabilities out | **what RL learns: the goal** |
| value v(s) | "how good is this position?" | the same net's guess of the reward still to come | a helper for learning |

#### 8.1 State and state space

The **state** is everything the agent needs to pick the next move. Here it is the
current stabilizer group, written as its canonical bit matrix (so two gate orders that
make the same code look the same), plus the number of steps left. Steps left is in the
state because "2 gates left" and "15 gates left" call for different moves. Without it
the state would not hold all the information, and RL theory assumes it does (the
Markov property). Step 7 adds log₁₀ η, so the same code under different noise counts
as a different state.

The **state space** is the set of all possible states: every code times every
steps-left value. The number of codes is the Step 3 count: 315 / 11,475 / 782,595 for
n = 3 / 4 / 5. The agent sees each state as (n−1)·2n bits + 1 number, which is
40 + 1 = 41 inputs at n = 5.

At n = 5 there are few enough states to keep a table with one entry per code. We use a
net anyway, for two reasons: at n = 6 there are already 103 million codes, and the
noise-aware agent (Step 7) has to handle η values it never saw. A net can generalize
to new inputs; a table can't.

#### 8.2 Action and action space

An **action** is one gate on the current code: H or S on any qubit, CNOT on any
ordered pair (control, target), or STOP. The **action space** is all of them:

$$|A| = \underbrace{n}_{H} + \underbrace{n}_{S} + \underbrace{n(n-1)}_{\text{CNOT}} + \underbrace{1}_{\text{STOP}} = 13,\ 21,\ 31 \quad \text{for } n = 3,\ 4,\ 5.$$

It is small and discrete: the net has one output per action. Some actions waste a
move (H twice does nothing, CNOT on a pair that is already "done" may not change K),
and the agent has to learn to avoid them. Step 8 makes the space smaller on purpose:
nearest-neighbor CNOTs only, like qubits on a real chip.

#### 8.3 Episode (one game)

An **episode** is one try: start from the "do nothing" code, apply gates one at a
time, stop. It ends at whichever comes first: the agent picks STOP, K reaches 0, or
T_max gates are used. T_max = 2 × the shortest perfect encoder found in Step 3, so
there is room to make mistakes but not to wander forever.

There are |A|^T_max possible episodes: at T_max = 20, 31²⁰ ≈ 10³⁰. Only 782,595 codes
exist, so a huge number of circuits lead to the same code. Training runs batches of
B = 256 episodes, then updates the net once.

#### 8.4 Reward and its scaling

The **reward** after each gate is the drop in score, divided by the starting score,
minus a small cost c per gate:

$$r_t = \frac{K_{t-1} - K_t}{K_0} - c .$$

The rewards add up (telescope): an episode's total is

$$\sum_t r_t = \frac{K_0 - K_\text{final}}{K_0} - c \times (\text{number of gates}).$$

So the agent is paid only for a good final code and a short circuit. The step-by-step
reward just tells it sooner which gates helped. We do not discount future rewards
(γ = 1). Episodes are short, and only the end result counts.

**Why divide by K₀.** Raw K values are tiny and change with p: K₀ ≈ p (one unseen
error costs order p). Dividing makes a perfect episode worth exactly 1 whatever p, η
or n are. The value head then always learns a number between 0 and 1, and one
learning rate works for every noise model. This matters most in Step 7, where one net
sees many η values in the same batch.

**The scaling trap: the last steps pay very little.** At n = 5 with depolarizing noise
(p = 0.05), the start code has K₀ = 0.054. Of its 18 bad pairs, 3 cost order p (an
error nobody notices) and 15 cost order p² (two errors mixed up). Fixing one p² pair
earns only

$$\frac{(p/3)^2}{K_0} \approx 0.005 .$$

(Checked 11/24 with a 20-line script; Step 4 checks it again in `env.py`.) So the
last few gates, the ones that turn an almost-good code into a perfect one, earn about
0.005 each. If a gate costs more than that, the agent learns to STOP early and never
finishes. Three ways out, in the order we try them:

1. Keep c well below 0.005, e.g. c = 10⁻³. Then 20 gates cost only 0.02, much less
   than the reward of 1 for a perfect code. **(Step 5: not enough. The agent still
   settled at K/K₀ = 0.02 and stopped exploring.)**
2. Add a bonus (e.g. +1) when K reaches 0. Simple, but it does nothing at n = 4, where
   no perfect code exists. **(Step 5: works, 3 of 3 seeds, shortest circuits.)**
3. Use r_t = log(K_{t−1} + ε) − log(K_t + ε), so every halving of K pays the same.
   This removes the trap but adds a knob ε. **(Step 5: works too, with ε = 10⁻³ K₀.
   Used for Step 7, where there is no K = 0 to give a bonus for.)**

This is also a reason to keep p = 0.05 rather than a "realistic" 10⁻³: the gap
between order-p and order-p² rewards is a factor of about 1/p.

**What Olle et al. do instead (Step 0).** They charge a penalty every step,
r_t = −Σ_μ λ_μ K_μ (their Eq. 10), where K_μ = 1 if error μ is a logical operator.
There is no STOP action and no gate cost, and γ = 0.99. The episode runs until K = 0
or the gate cap, so the agent is paid for reaching K = 0 *fast*, and it can't stop
early. That avoids the trap above in a different way. The leftover small penalties
just keep adding up until they are fixed. They report that this worked better than
paying only at the end. Their noise-aware agent divides the weights by the largest
error probability for each noise model (Eq. 14), the same job our 1/K₀ does. Step 5
tries both rewards.

#### 8.5 Policy (the goal) and value

The **policy** π_θ(a∣s) is what RL produces: a function that takes the state and gives
a probability for each of the |A| actions. Here it is a small net (41 inputs, two
layers of 128, 31 outputs) with weights θ. During training the agent *samples* from
these probabilities, so it keeps trying new gates (exploration). For testing it takes
the most likely gate every time (greedy). One greedy run builds a code in at most
T_max steps, with no search. The noise-aware policy π_θ(a∣s, η) is the real goal of
the project (section 9).

The **value** v(s) is the net's second output: its guess of the total reward still to
come from state s. It is not part of the answer. It helps the learning rule below by
showing which moves did better than expected.

#### 8.6 How the policy learns

**Learning rule (policy gradient).** Make the gates that led to better-than-expected
results more likely:

$$\nabla_\theta J = \mathbb{E}\Big[\sum_t \nabla_\theta \log \pi_\theta(a_t\mid s_t)\; A_t\Big],
\qquad A_t = G_t - v(s_t), \qquad G_t = \sum_{t' \ge t} r_{t'} .$$

G_t is the reward still to come after step t, and the **advantage** A_t is how much
better that was than the net expected. Plain policy gradient can take steps that are
too big and wreck the policy. **PPO** (proximal policy optimization) uses the same
rule but keeps the probability ratio ρ_t = π_new(a_t|s_t)/π_old(a_t|s_t) inside
[1 − ε, 1 + ε] in each update:

$$L = \mathbb{E}\Big[\min\big(\rho_t A_t,\ \operatorname{clip}(\rho_t,\,1-\epsilon,\,1+\epsilon)\,A_t\big)\Big].$$

We start with the plain rule plus a learned v(s) (actor-critic) and switch to PPO
only if learning turns out unstable.

### 9. Why RL instead of a search?

For one noise model, a search (random circuits, or simulated annealing from week 8)
also finds codes, and may be cheaper. What a search can't do is reuse its work: change
η and it starts over. A trained policy is a function from (code, η) to the next gate,
so one network gives a code for any η in a single pass of at most T_max gates.
Steps 6 and 7 test both halves of this claim.

---

## Words used here

- **[[n, k, d]]**: n physical qubits, k logical qubits, distance d. d = 3 fixes any
  single-qubit error. Everything here has k = 1.
- **Weight** of a Pauli string: the number of qubits it acts on (not I).
- **Distance d**: the weight of the smallest logical operator.
- **Stabilizer group S**: all products of the generators, 2ⁿ⁻¹ Pauli strings (signs dropped).
- **Normalizer N(S)**: Pauli strings that commute with every stabilizer.
- **Logical operator**: in N(S) but not in S. It changes the stored qubit unnoticed.
- **Syndrome**: which stabilizers an error anticommutes with (n − 1 bits).
- **Degenerate code**: two different errors with the same syndrome and the same effect,
  for example Z₁ and Z₂ in Shor's 9-qubit code.
- **Clifford gates**: H, S, CNOT and circuits made of them. They map Pauli strings to
  Pauli strings.
- **Canonical form**: the reduced row echelon form of the bit matrix over GF(2). Every
  generator list of the same group gives the same one, so it is a unique key per code.
- **Perfect code**: K = 0 for the chosen noise.
- **Encoder length**: the number of gates in a circuit that builds the code from the
  "do nothing" start.
- **State, action, episode, reward, policy**: section 8, with numbers for this project.
- **Episode / rollout**: one try at building a circuit. A batch of them is collected
  before each update.
- **Greedy policy**: always take the most likely action (used for testing, not training).
- **Noise-aware**: η is part of the input, so one policy serves every noise model.

## Known answers

| Quantity | Value | Source |
|---|---|---|
| Number of [[n, 1]] stabilizer codes, signs dropped | 315 / 11,475 / 782,595 / 103,378,275 for n = 3 / 4 / 5 / 6 | number of isotropic subspaces, ∏ᵢ₌₀ⁿ⁻² (2^{2(n−i)} − 1)/(2^{i+1} − 1); n = 3 confirmed by brute force 11/24 |
| Smallest code that fixes any single-qubit error | n = 5, the [[5,1,3]] code | Laflamme, Miquel, Paz & Zurek, PRL 77, 198 (1996); Bennett, DiVincenzo, Smolin & Wootters, PRA 54, 3824 (1996) |
| 5-qubit code generators | XZZXI, IXZZX, XIXZZ, ZXIXZ | same |
| 5-qubit code stabilizer weights | identity + 15 elements of weight 4; all 16 syndromes distinct | checked 11/24 |
| Hamming bound (t = 1, k = 1, nondegenerate) | 2ⁿ⁻¹ ≥ 1 + 3n | standard |
| Singleton bound (all codes) | n − k ≥ 2(d − 1) | Knill & Laflamme, PRA 55, 900 (1997) |
| Steane code [[7,1,3]] | X-type and Z-type generators IIIXXXX, IXXIIXX, XIXIXIX | Steane 1996 |
| Shor code [[9,1,3]], degenerate | Z₁Z₂, Z₂Z₃, Z₄Z₅, Z₅Z₆, Z₇Z₈, Z₈Z₉, X₁…X₆, X₄…X₉ | Shor 1995 |
| Smallest code that fixes single Z errors only | n = 3 (phase-flip repetition) | section 2 |

## Predictions (written before running)

| Question | Prediction | Why |
|---|---|---|
| Perfect codes for depolarizing noise at n = 3, 4 | none | Singleton bound |
| Perfect codes at n = 5 | some, all with the 5-qubit code's weights (1 + 15 of weight 4) | the 5-qubit code is believed unique up to relabeling qubits and local gates |
| Smallest perfect code for Z-only noise | n = 3 | phase-flip code |
| How rare a perfect 5-qubit code is | unknown, Step 3 measures it | |
| RL vs simulated annealing, one noise model, n = 5 | annealing about as fast, or faster | the search space is small |
| Best 4-qubit code as η grows | changes at least once, from a "balanced" code to a Z specialist | at high η only Z pairs count |
| Noise-aware agent at η values it never trained on | close to K*(η) | η enters smoothly |

## Ground rules

- Short, readable code. No try/except fallbacks, no silent defaults.
- The codes are numpy bit arithmetic (no stim or qiskit), so every line can be read.
  PyTorch is only for the policy net.
- Fixed seeds. Every number in Updates comes from a script in this folder.
- Time one unit (one BFS level, one training update) before any long run. Anything
  over ~10 minutes gets an estimate first and saves partial results.
- Stop at each step's check, write its update (numbers + plot), and wait before the
  next step.
- Plots use matplotlib defaults and go to `figures/stepN_*.png`.
- Everything is simulated, no lab data, so the folder is safe for the public fork.
  `data/` (code lists, nets) is git-ignored.
- Commit only when I say so, with no Claude co-author lines.
- Python: `~/anaconda3/bin/python3` (numpy 2.3.5, torch 2.15).

## Files (planned)

| File | Step | What |
|---|---|---|
| `paulis.py` | 1 | Pauli strings as bits, gate rules, canonical form |
| `check1.py` | 1 | gate rules vs dense matrices |
| `known_codes.py` | 1 | 3-qubit, 5-qubit, Steane and Shor generators |
| `kl.py` | 2 | noise weights, score K, brute-force distance |
| `check2.py` | 2 | known codes score right |
| `all_codes.py` | 3 | BFS over every code for n = 3, 4, 5 → `data/codes_n{n}.npz` |
| `env.py` | 4 | batched environment (many circuits at once) |
| `search.py` | 4 | lookup table of every gate move (n ≤ 5), random search, simulated annealing |
| `check3.py`, `check4.py` | 3, 4 | checks, numbers and plots |
| `agent.py` | 5 | policy/value net and the training loop |
| `step5_train.py`, `step6_compare.py`, `step7_noise_aware.py` | 5–7 | runs and plots |
| `step8_scaling.py` | 8 | n = 5–7 on a line: annealing without the lookup table, RL, Check 8 |

---

## Steps

### Step 0 — Read the paper (about 10 min)

Fan out sub-agents (Jim's week-1 lesson): one reads Olle et al. (latest arXiv
version), one reads the error-correction section of the Bukov-Marquardt review.
Report their state (what the agent sees), action set, reward formula, RL algorithm,
network size, and training cost for the 5-qubit code. Fill the table. No code.

Filled 11/24 from arXiv:2311.04750v3 (App. A–J read) and the review's Sec. IX.2.

| | Olle et al. | here |
|---|---|---|
| simulator | own Jax code, (n−k) × 2n check matrix, phases dropped; start Z_{k+1}…Z_n (Eq. 9, App. B) | numpy bits, same layout and start |
| state seen | the generator bits, 2n(n−k) inputs (Fig. 10); c_Z added for the noise-aware agent | canonical bits + steps left (+ log₁₀ η) |
| actions | {H, CNOT} all-to-all; {H, S, CNOT} for the noise-aware agent; no STOP; cap 20–50 gates | {H, S, CNOT} + STOP; T_max from Step 3 |
| error set | every Pauli of weight < d (Eq. 11); bad = commutes with all g and not in S | pairs of weight ≤ 1 errors = Paulis of weight ≤ 2, same bad test (Check 2.6) |
| weights | λ_μ = p_μ (Fig. 11 uses 10 p_μ); noise-aware: p_μ / max p_μ (Eq. 14) | w_a w_b, then ÷ K₀ |
| reward | −Σ λ_μ K_μ every step (Eq. 10); no gate cost; no end bonus | drop in K ÷ K₀ − c per gate (8.4); paper's reward as option B |
| algorithm | PPO (PureJaxRL): lr 5e-4, clip 0.1, entropy 0.01, γ 0.99, GAE λ 0.95 (Table I) | actor-critic, PPO if needed; use their numbers as defaults |
| network | separate actor and critic MLPs, 2 hidden layers of h = 16–400 (h = 16 for [[7,1,3]]) | one net, 2 × 128, two heads |
| cost | [[7,1,3]]: 4 agents in 19.5 s on one GPU, about 10⁶ steps each; 5-qubit not stated | to time in Step 5 |
| largest found | d = 3: [[20,13,3]], 45 gates; d = 5: [[15,2,5]], about 4 h; nothing at d ≥ 6 | 5 with a brute-force answer key; 6–7 stretch |
| noise | c_Z = log p_Z / log p_X, p_I = 0.9 (so p = 0.1); trained on c_Z ∈ {0.5, …, 2.0}, which is η ≈ 0.024 to 5.9 | η = p_Z/(p_X + p_Y), p = 0.05, η from 0.5 to 10⁴ |
| RL vs search | no head-to-head comparison, in the paper or the review | Step 6 does it |

Things to carry over:
- **Trivial-gate padding.** When K = 0 can't be reached, their agent fills the rest of
  the circuit with S gates that do nothing, and they removed these by hand. Our STOP
  action and gate cost are meant to prevent this. Step 5 checks for it.
- **Lower K ≠ lower failure rate** (their Eq. 15, Fig. 4). They picked the best of 714
  noise-aware runs by real failure probability. Mention this in the write-up.
- **The 5-qubit code's encoder** is about 10 gates in their Fig. 2 (read off the plot).
  Step 3 gives the exact shortest length.
- The review's only cited work comparing RL with annealing and random walks is Freire,
  Delfosse & Leverrier 2025 (arXiv:2501.09622). It is about erasure, not this
  problem, but it is the one to cite next to Step 6.

**Check 0:** the table is filled, and anything of theirs that should change Steps 2–5
is written into those steps before any code.

### Step 1 — Pauli strings as bits, gates as bit moves

`paulis.py`: a code is an (n−1) × 2n uint8 array. Functions: symplectic product;
H, S, CNOT (section 4 table); canonical form (reduced row echelon over GF(2)) and a
key (one integer from the canonical bits); all 2ⁿ⁻¹ group elements.

**Check 1** (all must pass):
1. Gate rules vs matrices: for n = 3, every gate (3 H, 3 S, 6 CNOT) and all 64 Pauli
   strings, U P U† computed with 8 × 8 matrices equals the Pauli string the bit rule
   predicts, up to a phase.
2. Commutation: for 1,000 random pairs of 4-qubit Pauli strings, the symplectic
   product is 0 exactly when PQ = QP (16 × 16 matrices).
3. Canonical form: multiplying one generator into another, or swapping rows, leaves
   the key unchanged. For 1,000 random codes, two keys are equal exactly when the two
   groups (as sets) are equal.
4. Group size is 2ⁿ⁻¹, and every element commutes with every other.

Plot: `figures/step1_codes.png`, the generators of the 3-qubit, 5-qubit, Steane and
Shor codes drawn as grids (I blank; X, Y, Z in three colors). Reusable for the
presentation.

### Step 2 — The Knill-Laflamme score K

`kl.py`: errors = I plus the 3n single-qubit Paulis, weighted from (p, η) as in
section 7 (default p = 0.05). Score K(S; η) from section 5: a pair is bad when the two
syndromes are equal (equal syndromes ⇔ E_a†E_b commutes with every stabilizer) and the
product is not in the group. Also `distance(S)`: the smallest weight in N(S) \ S, by
trying all 4ⁿ Pauli strings (fine up to n = 9: 262,144 strings).

**Check 2:**
1. 5-qubit code, depolarizing: K = 0, all 16 syndromes distinct, distance 3.
2. Steane and Shor codes: K = 0, distance 3. Shor must pass even though Z₁ and Z₂
   have the same syndrome, because Z₁Z₂ is a stabilizer. A checker that only asks
   "are all syndromes different?" fails Shor, so this catches the most likely bug.
3. Phase-flip code: K = 0 for Z-only noise, K > 0 for depolarizing (X₁ is invisible),
   distance 1. Bit-flip code: K > 0 for every η in our family, even η = 0, because
   there X and Y are equally likely and Y₁ looks like X₁. (Corrected 11/24: an
   earlier draft said "the reverse", but our η family never gives X-only noise.)
6. Same bad set as the paper: on 500 random codes plus the 5-qubit code, K = 0
   exactly when distance ≥ 3.
4. "Do nothing" start for n = 2: K matches a count done by hand (written in the update).
5. Noise is the same on every qubit, so relabeling the qubits of a code never changes K.

Plot: `figures/step2_scores.png`, K vs η (log axis, 0.5 to 10⁴) for each known code.

### Step 3 — Every code for n ≤ 5 (the answer key)

`all_codes.py`: breadth-first search from the "do nothing" code. Each level applies
every gate to every new code, takes the canonical key, and keeps codes not seen
before. The level where a code first appears is its **shortest encoder length**, and
storing (parent, gate) gives a shortest circuit for every code. Then compute K for
every code on an η grid, and K*(η) = the best K over all codes.

Cost: n = 5 is 782,595 codes × 30 gates ≈ 23 million gate applications plus
canonical forms, vectorized over each BFS level. Time n = 4 (11,475 codes) first and
scale up; expect a few minutes for n = 5. If the estimate is over 15 minutes, save each
level to `data/` as it finishes.

**Check 3:**
1. Codes found = 315 / 11,475 / 782,595 for n = 3 / 4 / 5. The count formula (group
   theory) and the BFS (brute force) are independent.
2. Depolarizing: no code with K = 0 at n = 3 or 4 (the Singleton bound, now checked on
   every code, degenerate ones included). At n = 5 some codes have K = 0, and each one
   has distance 3 and the 5-qubit code's weights (identity + 15 of weight 4).
3. Z-only noise: codes with K = 0 exist at n = 3.
4. Round trip: replaying the stored shortest circuit for 100 random codes rebuilds
   each code's key.

Plot: `figures/step3_answer_key.png`, three panels: (a) histogram of K over all codes,
n = 3, 4, 5, depolarizing (how rare perfect codes are); (b) histogram of shortest
encoder length; (c) K*(η) vs η for n = 3, 4, 5.

Numbers for the update: how many 5-qubit codes are perfect (and what fraction); the
shortest encoder for a perfect 5-qubit code; for n = 4, which code is best at each η
and where the best code changes.

### Step 4 — Environment and non-RL baselines

`env.py`: B circuits at once (arrays of shape B × (n−1) × 2n). `reset()`, and
`step(actions)` returning (observation, reward, done). Observation = the canonical
bit matrix, flattened, plus steps left (plus log₁₀ η in Step 7). Actions = every gate
plus STOP. T_max = 2 × the shortest perfect encoder from Step 3. Two reward modes
(from Step 0):
- **A (ours):** r_t = (K_{t−1} − K_t)/K₀ − c, STOP allowed, γ = 1 (section 8.4), with c
  set from the smallest reward step measured here.
- **B (paper):** r_t = −K_t/K₀ every step, no STOP, γ = 0.99. Ends at K = 0 or T_max.

`search.py`:
- Random search: random gate sequences of length T_max; record the best K seen and
  the number of evaluations used.
- Simulated annealing over the gate sequence (week 8): change one gate, recompute the
  final K, accept by Metropolis. Week-8 lesson: if it cools too fast it turns greedy
  early, so choose T0 and the cooling rate with that in mind.

**Check 4:**
1. Replaying a shortest perfect circuit from Step 3 in `env` ends with K = 0 and
   done = True at the right step.
2. On 1,000 random circuits, `env`'s final K equals `kl.py`'s K for the same code
   (two separate code paths agree).
3. Random search: the fraction of random length-T_max circuits that end on a perfect
   code, next to the fraction of perfect codes among all codes (Step 3). Random
   circuits don't sample codes evenly, so a difference is expected. Report it, don't
   judge it.
4. Annealing finds a perfect 5-qubit code from 10 of 10 seeds; record the median
   number of evaluations.
5. Reward scale (section 8.4): `env` gives K₀ = 0.054 for the n = 5 start code at
   p = 0.05, and the smallest nonzero reward step over the Step 3 codes is about 0.005.
   Write down the c chosen, with c × T_max ≪ 1 and c below that smallest step.

Plot: `figures/step4_baselines.png`, fraction of seeds that found a perfect code vs
evaluations (log axis), random vs annealing.

### Step 5 — RL agent, one noise model

`agent.py`: one net with two heads. Input: the observation from `env`. Body: two
layers of 128, ReLU. Policy head: one logit per action. Value head: one number.
Train on batches of B = 256 episodes with the rule in section 8 (advantage =
reward-to-go − value), plus an entropy bonus so it keeps exploring. Add PPO clipping
only if the learning curve is unstable. Defaults from the paper's Table I: lr 5e-4,
entropy 0.01, clip 0.1, GAE λ 0.95. Their [[7,1,3]] needed h = 16 and about 10⁶ steps,
so 2 × 128 is plenty at n = 5. Train with reward A and reward B (Step 4) on part (b),
same seeds, and keep the one that learns. Count trivial gates (ones that leave the
code unchanged) in the greedy circuits.

Order (Jim, 11/24: small n first, it saves time):
(a) warm-up, n = 3 with Z-only noise (should find a phase-flip code fast);
(b) n = 3 with depolarizing noise against n = 3 baselines (quick version of Step 6);
(c) n = 5 with depolarizing noise.
Every gate applied during training is counted, so each run also gives an RL curve for
the Step 4 plot.

Cost: time one update first. Each training run aims at ≤ 10 minutes and saves the net
every few minutes.

**Check 5:**
1. Warm-up: the greedy policy ends at K = 0, on a code that is in Step 3's list of
   perfect codes for Z-only noise.
2. n = 5: the greedy policy ends at K = 0 for 3 training seeds. Every code found has
   distance 3 by brute force (Step 2) and weights 1 + 15 of weight 4.
3. The agent's circuit is never shorter than Step 3's shortest encoder for the same
   code (shorter would mean a bug). Report how many gates longer it is.
4. Learning curve: mean final K/K_start vs episodes falls to 0 (3 seeds).

Plots: `figures/step5_learning.png` (mean final K and success rate vs episodes,
3 seeds); `figures/step5_found_code.png` (the code found, drawn as in Step 1, with its
circuit as a gate list).

### Step 6 — Does RL beat search? (one noise model)

(Jim, 11/24: put RL on the same plot as random search and annealing. Annealing is
clearly better than random, so the question is RL vs annealing. This step makes that
plot, `figures/step6_compare.png`: the Step 4 curves plus RL, at n = 3 first, then
n = 5.)

Same budget for everyone: count every evaluation of K (one gate applied = one
evaluation), and RL training steps count too. 10 seeds each of random search,
annealing and RL, at n = 5 with depolarizing noise.

**Check 6:** all three run to the same budget and the plot is made. No pass/fail on
who wins. The prediction is that annealing is about as fast; whatever happens is the
result.

Plot: `figures/step6_compare.png`, fraction of seeds that found a perfect code vs
evaluations (log axis), three curves.

### Step 7 — Noise-aware agent

Add log₁₀ η to the input. Each training episode draws η from a few training values,
e.g. {10⁻³, 10⁻², 0.1, 0.5, 3, 30, 10³}. Test on a fine grid from 10⁻³ to 10⁴, mostly
η values never seen in training. Use n = 4 (no perfect code, so the best code really
depends on η) and n = 3. Step 3 gives K*(η) exactly for both.

Changed after Step 3: from η = 0.5 to 10⁴, a single code class is best at both n = 3
and n = 4, so the original range had nothing to switch. The switches are at X/Y-heavy
noise: n = 3 switches exactly at η = 0.5, and n = 4 at η ≈ 0.0126 (p = 0.05). The n = 4
switch moves with p (0.0025 / 0.0126 / 0.025 for p = 0.01 / 0.05 / 0.1). So p is a good
second knob: train on (η, p) and test whether the agent's switch point moves with p.
The paper's noise-aware range (η ≈ 0.02 to 6) also includes X/Y-heavy noise.

**Check 7:**
1. K_agent(η) within 10% of K*(η) at the training η values.
2. The same at the unseen η values (it interpolates rather than memorizes).
3. The agent changes its code near the η where Step 3's best code changes
   (n = 4: η ≈ 0.0126 at p = 0.05; n = 3: η = 0.5).
4. Cost: total evaluations to get good codes at 20 η values, one trained policy vs
   20 separate annealing runs.

Plot: `figures/step7_noise_aware.png`, K*(η) as a line and the agent's K(η) as points
(filled = training η, open = unseen); below it, which code each picks vs η.

### Step 8 — Past brute force (stretch)

n = 6 (103 million codes) and n = 7 are too many to list, so there is no answer key;
the Step 2 checks are the only truth. Depolarizing noise, nearest-neighbor CNOTs only
(qubits on a line, like real chips).

**Check 8:** every code found has K = 0 and distance 3 by brute force. At n = 7,
compare its weights with the Steane code's.

Plot: `figures/step8_scaling.png`, training cost and encoder length vs n.

### Step 9 — Figures and write-up

Pick 3–4 figures for the portfolio page and a possible 12/8 presentation: the code
grids (Step 1), the answer key (Step 3), RL vs search (Step 6), the noise-aware result
(Step 7). Write a README: what was found, what was checked, and where RL earned its
place and where it didn't.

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

### Step 0 — Read the paper
Run 2026-11-24, two sub-agents in parallel (about 1.5 min each): one read the full
arXiv:2311.04750v3 with appendices, the other read Sec. IX of arXiv:2601.18953v1.

**Check 0: done.** The table in Step 0 is filled, and these changes went into the
later steps before any code:

| Finding | Changed |
|---|---|
| Their bad set (Paulis of weight < d that are logical operators) equals our bad pairs | Step 2 Check 6 tests it |
| Their reward is a per-step penalty −Σλ K, with no STOP and no gate cost | Step 4 reward B, Step 5 trains A and B; section 8.4 note |
| PPO hyperparameters, and h = 16 is enough for [[7,1,3]] | Step 5 defaults |
| They padded circuits with trivial S gates and removed them by hand | Step 5 counts trivial gates |
| Neither paper compares RL head-to-head with search | Step 6 is new ground |

What it means: our setup matches the paper except for the reward and the noise range.
Their noise-aware range is mild bias in both directions (η ≈ 0.02 to 6). Ours goes
to strong Z bias (up to 10⁴), where cat qubits live.

### Step 1 — Pauli strings as bits
Run 2026-11-24, `python check1.py`, 1.4 s.
![the four known codes as Pauli grids](figures/step1_codes.png)

**Check 1: pass.**

| Check | Result | Needed |
|---|---|---|
| U P U† = bit rule, 12 gates × 64 strings (n = 3, 8 × 8 matrices) | 768 / 768 | all |
| symplectic product 0 ⇔ PQ = QP, 1,000 random 4-qubit pairs (494 commute) | 1000 / 1000 | all |
| 10 random row operations leave the key unchanged (1,000 codes, n = 3–5) | 1000 / 1000 | all |
| key equal ⇔ group equal, 1,000 codes n = 3 (300 distinct codes, 1,608 equal pairs) | 0 mismatches | 0 |
| same, n = 4 (945 distinct, 56 equal pairs) | 0 mismatches | 0 |
| batched canonical form = one code at a time (200 codes, n = 5) | equal | equal |
| 2ⁿ⁻¹ distinct, all commuting (5 known + 200 random codes, n = 3–7) | yes | yes |

What happened on the way: nothing failed. Random codes for these tests come from
40 random gates applied to the "do nothing" code. The n = 3 test sees 300 of the 315
codes, so both directions of "key equal ⇔ group equal" really get tested.
`canonical()` works on a whole batch at once, which Step 3 needs, and it matches the
one-code-at-a-time result. `known_codes.py` was moved up from Step 2 because the plot
needs it.

What it means: the bit picture is right. Gates, commutation and code identity can now
be trusted without any 2ⁿ-sized matrices.

### Step 2 — Knill-Laflamme score
Run 2026-11-24, `python check2.py`, 0.7 s. p = 0.05.
![K vs noise bias for known codes](figures/step2_scores.png)

**Check 2: pass** (after two fixes to the check itself, below).

| Check | Result | Needed |
|---|---|---|
| 5-qubit, depolarizing | K = 0, 16 distinct syndromes, d = 3 | 0, 16, 3 |
| Steane | K = 0, d = 3, 22 of 22 syndromes distinct | 0, 3 |
| Shor (degenerate) | K = 0, d = 3, only 22 of 28 syndromes distinct | 0, 3 |
| a naive "all syndromes different" test on Shor | fails, as it should | fails |
| phase flip: Z-only / depolarizing / d | 0 / 0.0508 / 1 | 0 / > 0 / 1 |
| bit flip: Z-only / depolarizing / η = 0 / d | 0.150 / 0.0508 / 0.0019 / 1 | > 0 / > 0 / > 0 / 1 |
| n = 2 start vs hand count, η = 0.5, 10, ∞ | 0.051667, 0.052485, 0.052500 (all equal) | equal |
| n = 5 start, depolarizing, vs 3w + 15w² (w = p/3) | 0.054167 vs 0.054167 | equal |
| relabeling qubits, 500 random 5-qubit codes, η = 3 | max diff 1e-17 | < 1e-12 |
| K = 0 ⇔ d ≥ 3 (the paper's test), 501 codes | 0 mismatches (1 code with d = 3) | 0 |

Hand count for the n = 2 start (S = ⟨Z₂⟩). The bad pairs are (I, X₁), (I, Y₁), (I, Z₁);
the same-qubit pairs X₁Y₁, X₁Z₁, Y₁Z₁; and each of X₁, Y₁, Z₁ paired with Z₂. So

$$K = (p_X + p_Y + p_Z) + (p_Xp_Y + p_Xp_Z + p_Yp_Z) + p_Z(p_X + p_Y + p_Z).$$

What happened on the way: two checks failed on the first run, and in both the check
was wrong, not `kl.py`. (1) Relabeling gave a difference of 1e-17: float rounding,
because the same weights are added in a different order. The check now uses a
tolerance. (2) The plan said the bit-flip code is "the reverse" of the phase-flip code.
But no η in our family is X-only: at η = 0, X and Y are equally likely, Y₁ has the
same syndrome as X₁, and X₁Y₁ ∝ Z₁ is a logical operator. So K = 0.0019 > 0. The plan
text is corrected. The plot first hid the three perfect codes on top of each other and
put the legend over the bit-flip curve. Fixed.

What it means: K handles degenerate codes correctly (Shor passes), and it finds the
same codes as the paper's test. The n = 5 start gives K₀ = 0.054, which is the number
section 8.4 uses for the reward scale. The phase-flip curve already shows the η
dependence that the noise-aware agent has to learn: it goes from as bad as doing
nothing at η = 0.5 to K ≈ 0 above η ≈ 100.

### Step 3 — Every code for n ≤ 5
Run 2026-11-24. `python all_codes.py N` for N = 3, 4, 5 takes 0.0 / 0.3 / 39 s
(`data/codes_n5.npz`, 9.7 MB). `python check3.py` takes 18 s.
![answer key: score of every code, encoder lengths, best K vs bias](figures/step3_answer_key.png)

**Check 3: pass.**

| Check | Result | Needed |
|---|---|---|
| codes found, n = 3 / 4 / 5 | 315 / 11,475 / 782,595 | the count formula, exactly |
| n = 3 and n = 4, depolarizing: codes with K = 0 | 0 and 0 (best K = 0.0186, 0.00167) | 0 |
| n = 5, depolarizing: codes with K = 0 | 2,592 (0.331%), all d = 3, all weights 1 + 15 × wt 4 | > 0, all d = 3 |
| those 2,592 = the 5-qubit code under 120 relabelings × 6⁵ local gates | equal sets | equal (extra check) |
| n = 3, Z-only: codes with K = 0 | 32 of 315 | > 0 |
| replaying the stored shortest circuit, 100 random codes per n | 100 / 100 each | all |

Numbers:
- The BFS takes 7 / 10 / 13 levels for n = 3 / 4 / 5. The mean encoder length is
  4.5 / 7.0 / 9.7 gates. The last level always holds one code, YI…I plus pairs of Ys,
  the farthest from the start.
- **Perfect 5-qubit codes:** 2,592 of 782,595 (1 in 302). They need 10 gates (60 codes),
  11 (552) or 12 (1,980). None is shorter than 10, so **T_max = 20**. One shortest
  encoder: H₂, CNOT₂₅, CNOT₂₁, H₂, CNOT₂₃, CNOT₁₄, CNOT₁₃, H₁, CNOT₁₅, CNOT₁₂ (qubits counted
  from 1), giving XIZXZ, IXZYY, IZXXX, ZZZZI. The paper's Fig. 2 shows about 10 gates.
- **Perfect for Z-only noise:** n = 3: 32 codes; n = 4: 2,880. The shortest encoder is
  4 gates for both.
- **Best code vs η, p = 0.05.** A code class is how many bad pairs it has of each
  type, which fixes K(η) completely.

  | n | η range | best class (bad pairs (I,x) (I,z) (x,x) (x,z) (z,z)) | codes | example |
  |---|---|---|---|---|
  | 3 | 10⁻³ to 0.5 | (0, 1, 3, 4, 0) | 6 | XXZ, ZZI |
  | 3 | 0.5 to 10⁴ | (1, 0, 2, 5, 0) | 24 | YZY, IXX |
  | 4 | 10⁻³ to 0.0126 | (0, 1, 1, 4, 0) | 48 | XIZZ, ZXXI, IZZI |
  | 4 | 0.0126 to 10⁴ | (0, 0, 2, 4, 0) | 480 | XZIZ, IYZY, ZIXX |

  At η = 0.5 exactly, several classes tie (8 at n = 3, 3 at n = 4). The n = 4 switch
  moves with p: η ≈ 0.0025 / 0.0126 / 0.025 for p = 0.01 / 0.05 / 0.1.

Predictions vs results:

| Prediction | Result |
|---|---|
| no perfect depolarizing codes at n = 3, 4 | right |
| perfect 5-qubit codes all look like the 5-qubit code | right, and they are exactly its orbit: the code is unique up to relabeling and local gates |
| smallest perfect Z-only code at n = 3 | right (32 codes, 4 gates) |
| how rare a perfect 5-qubit code is | 1 in 302 codes, and among the longest to build (10 to 12 gates, vs 9.7 on average) |
| best 4-qubit code changes as η grows from 0.5 | **wrong**: one class wins from 0.5 to 10⁴. The only switch is at η ≈ 0.0126 (X/Y-heavy noise) |

What happened on the way: the first version of the plot hid the K = 0 bin inside a bin
that also held near-perfect codes (it looked like 30% perfect). It also used a symlog
axis that made a fake kink at 10⁻⁴. Both are fixed: K = 0 is now a separate star, and
the axis is plain log. The η scan from 10⁻³ was added to `check3.py` after the first
run showed nothing changing above 0.5.

What it means: the answer key is complete and checked two independent ways (count
formula and uniqueness orbit). For the RL agent, 1 in 302 is not rare: random search
over codes would find one in a few hundred tries. The real question for Step 6 is
whether random *circuits* land there as often, since perfect codes are far from the
start. Step 7 is changed to include X/Y-heavy noise and p as a second knob, because
that is where the best code actually changes.

### Step 4 — Environment and baselines
Run 2026-11-24, `python check4.py`, 21 s. The first run also builds the lookup table
`data/next_n5.npy` in 19 s: for each of the 782,595 codes, the code that each of the
30 gates leads to. n = 5, depolarizing, p = 0.05, T_max = 20, c = 10⁻³.
![random circuits vs simulated annealing](figures/step4_baselines.png)

**Check 4: pass.**

| Check | Result | Needed |
|---|---|---|
| shortest perfect circuit (10 gates) in `env`, reward A | K = 0, done at gate 10, return 0.9900 = 1 − 10c | K = 0, done at 10 |
| same, reward B | K = 0, done at gate 10, return −3.118 | K = 0, done at 10 |
| 1,000 random circuits (some press STOP), A and B: final K from `env` / `kl.py` / table | identical, same codes, returns add up as in 8.4 | equal |
| random length-20 circuits ending on a perfect code / passing through one | 0.0055% / 0.021% (share of all codes: 0.33%) | report |
| annealing, 10 seeds, 20,000 proposals each | 10 / 10, median 32,190 evaluations | 10 / 10 |
| K₀ of the start code; smallest nonzero one-gate change in K (all 23M moves) | 0.0542; 0.0051 × K₀ | c below it |

Numbers:
- **Random circuits land on perfect codes 60× less often than a random code would be
  perfect** (0.0055% vs 0.33%). Perfect codes are 10–12 gates from the start, and a
  random walk of 20 gates mostly wanders near codes that are easy to reach. This is
  why the search space is harder than "1 in 302" suggests.
- Evaluations until the first perfect code, per seed. Random circuits: 36k to 347k,
  median about 60k. Annealing: 1.8k to 109k, median 32k. **Annealing is only about 2×
  better than random,** with T0 = 0.3 and T1 = 10⁻³ (not tuned).
- `env.step` takes 11 ms for B = 1,000 circuits (bit arithmetic, no table). So
  10⁶ RL steps cost about 10 s of environment time. The paper needed about 10⁶ steps
  for [[7,1,3]].
- **The bar RL has to clear in Step 6** is about 3 × 10⁴ evaluations, counting every
  training step. The paper's step count suggests RL will need far more than that. If
  so, that is the result, not a failure.

What happened on the way: no check failed. The first run printed a Python deprecation
warning (`~` on a plain bool, in the check code). Fixed.

What it means: the environment is right for both reward modes and agrees with two
independent code paths. The reward scale from 8.4 is confirmed: c = 10⁻³ is 5× below
the smallest step. The baselines set a clear target for Steps 5 and 6.

### Step 5 — RL agent, one noise model
Run 2026-11-24.
- `python step5_train.py small`: parts (a) and (b), 12 runs, 47 s in total.
- `python step5_train.py big MODE SEED 5 [bonus=1 | log=1e-3]`: part (c), 3–5 min per
  run, two at a time.
- `python step5_report.py`: the checks and plots.

B = 256 episodes per update, lr 5 × 10⁻⁴, entropy 0.01, plain actor-critic (no PPO).
Timing at n = 5: 0.1–0.2 s per update.

![learning curves](figures/step5_learning.png)
![the code the agent found](figures/step5_found_code.png)

**Check 5: pass, with reward A + a +1 bonus at K = 0.** Plain reward A and the paper's
reward B both failed at n = 5 (below).

| Check | Result | Needed |
|---|---|---|
| 1. warm-up, n = 3 Z-only, rewards A and B, 3 seeds each | 6 / 6 greedy circuits reach K = 0 in 4 gates (= shortest) | all |
| (b) n = 3 depolarizing, A and B, 3 seeds each | 6 / 6 reach K* = 0.01861 | all |
| 2. n = 5, reward A + bonus, 3 seeds | 3 / 3 reach K = 0, d = 3, weights 1 + 15 × wt 4, **10 gates = the shortest encoder** | 3 / 3 |
| n = 5, reward A + log (ε = 10⁻³), 1 seed (info) | K = 0, d = 3, 11 gates | — |
| n = 5, plain reward A, 1 seed (info) | stuck at K = 0.00111 = 4w² (K/K₀ = 0.021), 20 gates | — |
| n = 5, reward B (paper), 1 seed (info) | stuck at the same K, entropy fell to 0.03 | — |
| 3. no greedy circuit shorter than Step 3's shortest encoder | min (gates − shortest) = 0 | ≥ 0 |
| 4. learning curve falls to K*/K₀ | yes for (a), (b), and (c) with the bonus or log reward | yes |

Numbers:
- With the bonus, the greedy policy first gives a perfect code after about 3.1–3.3 M
  evaluations (updates 600–660, about 1 min). With the log reward it takes 4.6 M
  (update 920).
- No trivial gates appeared in any greedy circuit: every gate changes the code.
- The circuit found by seed 0 is H₅ CNOT₅₄ CNOT₅₂ H₅ CNOT₅₁ CNOT₁₃ H₁ CNOT₁₄ CNOT₂₃ CNOT₅₁.
  Its first generator is XZZXI, the same as in the textbook 5-qubit code.

What happened on the way:
- **The scaling trap from section 8.4 was real.** Plain reward A and reward B both
  settled on a code with four leftover p²-pairs (K/K₀ = 0.021). With reward A, 3.5% of
  episodes reached a perfect code around update 500, then the policy gave them up for
  the safe near-perfect code. The final 2% of reward was not worth the risk. Reward B's
  entropy collapsed to 0.03, so it stopped exploring. The +1 bonus fixed this on the
  first try. The log reward fixed it a bit more slowly.
- The paper didn't hit this, which fits section 8.4. Their p = 0.1 makes the p²-terms
  twice as large relative to K₀, and their weights are 10 p_μ.
- At n = 3 (b), reward A never presses STOP. It uses all 6 gates, moving between
  equally good codes, because the gate cost c = 10⁻³ is too small to matter.
- Two bugs in my scripts, both fixed: a duplicate field name in `np.savez`, and a check
  that first counted the stuck plain-A/B runs as Check 5 failures (they are reported
  as info now).

What it means: the agent can discover the 5-qubit code and its shortest encoder from
scratch. But the reward had to be designed around the problem's scale. That is the
same lesson the review lists as an open problem.

**Check 5b, forced detours (12/17, `check8_detour.py`, 1 s).** Does the trained agent recover
from a move it did not choose? Force the first move (each of the 30 gates) or the first two
(all 900 pairs), then let the network play greedily to T_max = 20.

| Seed | 1 forced move → K = 0 | of the 8 that change the code | 2 forced moves → K = 0 |
|---|---|---|---|
| 0 | 25/30 | 3/8 (its own H5, CNOT12, CNOT13) | 623/900 (69.2 %) |
| 1 | 24/30 | 2/8 | 581/900 (64.6 %) |
| 2 | 25/30 | 3/8 | 623/900 (69.2 %) |

The 22 moves that leave the start code unchanged (S anywhere, H1, CNOTs between |0⟩ qubits)
never hurt. After the others the greedy agent usually repeats one CNOT until it runs out.
Sampling its moves instead (200 games per code-changing move) does not help: seed 0 gets
H2 0 %, H3 0 %, H4 0 %, CNOT14 7 %, CNOT15 0 %. Each seed memorized its own route; the
reward never asked for more. The page's live Figure 6 runs seed 0's network in the browser
(export_web.export_policy → web/policy_n5.json; logits match PyTorch to 5e−5).

### Step 6 — RL vs search
Run 2026-11-24, `python step6_compare.py 3` (2 s) and `python step6_compare.py 5` (25 s);
the learned curves come from the Step 5 runs. One gate applied = one evaluation for
everyone, and RL training counts. (Jim's suggestion: RL on the same plot as the
baselines.)
![RL vs search, n = 3 and n = 5](figures/step6_compare.png)

**Check 6: done** (same budget unit, 10 seeds for the searches and for RL discovery).

| n = 5, depolarizing | found | median evaluations |
|---|---|---|
| random circuits | 10 / 10 | 40,600 |
| simulated annealing | 10 / 10 | 28,690 |
| RL, first discovery (any training episode hits K = 0) | 10 / 10 | 62,586 |
| RL, learned (greedy policy perfect from then on), reward A + bonus | 3 / 3 | 3.2 M |
| RL, learned, reward A + log | 1 / 1 | 4.6 M |
| RL, learned, plain A / B | 0 / 1 each | never, in 5 min |

At n = 3 (target K* = 0.0186) the order is the same: random 21, annealing 30,
RL discovery 663, RL learned 1.1 × 10⁵ (A) and 3.1 × 10⁵ (B).

What it means: **for one noise model, RL loses to plain search**: about 2× worse than
annealing at first discovery, and about 100× worse before the policy has *learned*
the code. Discovery is no better than random, because the early policy is random and
pays 256 parallel episodes per step. This matches the prediction ("annealing about as
fast, or faster"). Annealing beats random by only about 1.4×, which is also small: the
space is small enough that random search is a strong baseline. RL earns its place only
if one trained policy replaces many searches. That is Step 7.

### Step 7 — Noise-aware agent
Run 2026-11-24, `python step7_noise_aware.py 4 A 5 log=1e-6`, 5 min (19k updates, 32 M
evaluations). n = 4, T_max = 14. Training noise: 7 values of η × p ∈ {0.01, 0.05, 0.1}.
Reward A + log reward. The +1 bonus can't be used here: n = 4 has no perfect code, and
a bonus for reaching K* would hand the agent the answer key.
![noise-aware agent, n = 4](figures/step7_noise_aware_n4.png)

**Check 7: partial.**

| Check | Result | Needed |
|---|---|---|
| 1. K within 10% of K* at training noise (12 test points) | 4 / 12 | all |
| 2. same at unseen noise (104 points, including unseen p = 0.03) | 83 / 104 | most |
| exact best class, seen / unseen | 3 / 12, 57 / 104 | — |
| 3. switches code where Step 3's best code switches (η ≈ 0.0126 at p = 0.05) | **no**: it switches, but at the wrong η and to the wrong classes | yes |
| 4. cost vs 20 separate annealing runs | not done yet | — |

What the agent does:
- **η = 1.8 to 6,000, every p:** the best class (0, 0, 2, 4, 0). That is 15 η values ×
  4 p values, mostly unseen. One network gives the best 4-qubit code for any Z-biased
  noise in a single 14-step pass.
- **η = 0.3 to 1:** (0, 0, 3, 2, 1), one of the classes that tie at η = 0.5. Within 10%.
- **η ≤ 0.18:** (0, 0, 2, 6, 0), a near-miss with K about 1.5–2× K*. The true best
  codes there, (0, 1, 1, 4, 0) below η ≈ 0.01 and (0, 0, 2, 4, 0) above, are never
  picked.
- **η = 10⁴**, beyond the largest training η (10³): a wrong class. It does not
  extrapolate.
- At a given η it picks the same class for every p, so it has not learned that the
  switch point moves with p.

What happened on the way:
- First run with ε = 10⁻³: 14 / 104 within 10%. At n = 4, K*/K₀ runs from 2 × 10⁻⁶ to
  0.06, and the log reward is flat below ε. So the last steps were invisible, the same
  trap as Step 5, now inside the log. ε = 10⁻⁶ fixed most of it. The old figure is kept
  as `figures/step7_noise_aware_n4_eps1e-3.png`.
- Training was still improving when the 5-minute cap hit: the fraction of episodes
  reaching K* went from 0 to 0.58 in the last 40 s. Longer training is the obvious
  next try.
- A quick n = 3 test (1.5 min, ε = 10⁻³) showed the same pattern: right on the Z side,
  wrong on the X side.
- Plot fixes: class labels printed as `np.int64(...)`, and the tolerance for "best" was
  absolute and hid a real 5 × 10⁻¹³ gap at η = 10⁴. It is relative now.

What it means so far: the noise-aware policy works on the Z-biased half, the half that
matters for cat qubits. It does not yet find the X-side switch, so the claim "one
network replaces many searches" holds for part of the noise range, not all of it.

#### Longer runs, six seeds (2026-12-17)
`python step7_noise_aware.py 4 A 15 log=1e-6 seed=S [xside=0.5]`: six runs at once,
3 cores each (all 18 cores), 15 min each, 79–90 M evaluations per run. Three seeds with
the settings above, and three that draw half of all episodes from X-heavy noise
(η ≤ 0.1), to test whether the X side failed for lack of training signal. Each run
writes its own `figures/step7_<tag>.png` and `data/step7_<tag>_test.json`. The GPU was
not used: one update spends about 30 ms in the environment (NumPy) and 5 ms in the
2 × 128 network, and that network is slower on the GPU (8.9 ms) than on the CPU (5.1 ms).

| run | within 10 % of K*, seen / unseen | exact best class, seen / unseen |
|---|---|---|
| 5 min, seed 0 (above) | 4 / 12, 83 / 104 | 3 / 12, 57 / 104 |
| 15 min, seeds 0 and 1 | 7 / 12, 92 / 104 | 7 / 12, 92 / 104 |
| 15 min, seed 2 | 1 / 12, 14 / 104 | 0, 0 (stuck early) |
| 15 min, X-heavy half, seeds 0 and 2 | 7 / 12, 92 / 104 | 7 / 12, 92 / 104 |
| 15 min, X-heavy half, seed 1 | 1 / 12, 26 / 104 | 0, 0 (stuck early) |

- **The four runs that learned all give the same code class, (0, 0, 2, 4, 0), at every
  noise level**, with one 8- or 9-gate circuit per run. The agent ignores its noise inputs. That
  class is the best one everywhere except strongly X-heavy noise: below η ≈ 0.0025,
  0.0126 and 0.025 at p = 0.01, 0.05 and 0.1, Step 3's switch points.
- Below the switch the best class is (0, 1, 1, 4, 0), and the agent's code is up to
  1.92× worse in K (p = 0.1, η = 0.001). That class is not harder to build (shortest encoder 5 gates, against
  7 for the agent's class), but it is 10× rarer: 48 codes against 480.
- Drawing half of all episodes from X-heavy noise changed nothing.
- 2 of 6 seeds got stuck early and never learned.

**Check 7 now:** 1. 7 / 12; 2. 92 / 104; 3. **no**: it never switches (the 5-minute run
switched, but in the wrong place); 4. below.

**Check 7.4: cost.** `python check7_cost.py TAG ...` (3 s, log in
`data/check7_cost_log.txt`). Annealing (the Step 6 baseline), 10 seeds per noise model,
on the 29 values of η at p = 0.05: every seed finds the exact best code at every η, with
a median of 651 to 7,378 evaluations, 76,160 for all 29. One trained policy: 79–90 M
evaluations of training, then at most 14 evaluations per noise model, right at 24 of the 29. Training
pays off only after about 33,000 noise models (cost.json: 33,152), and even then it is wrong on the X side.

What it means: at n = 4, "one network replaces many searches" does not hold. The space
is small (11,475 codes), so annealing is cheap, and the agent learns one robust code
instead of a rule that depends on the noise. RL would need a problem where each search
is expensive, which means larger n (Step 8).

### Step 8 — Past brute force
Run 2026-12-17, `python step8_scaling.py anneal N SEED T_MAX 30000` (one seed per process,
up to 18 at once), `python step8_scaling.py rl N SEED 12 24` (9 runs × 2 threads, 12 min),
`python step8_scaling.py report`. About 22 min of wall time, all 18 cores. Depolarizing, p = 0.05,
qubits on a line: CNOT only between neighbors, so 19 / 23 / 27 actions at n = 5 / 6 / 7.
GPU not used, for the Step 7 reason (the environment is NumPy, and the net is tiny).
![cost and encoder length vs n](figures/step8_scaling.png)

New code:
- `paulis.actions(n, line=True)` and `CodeEnv(..., line=True)`: the neighbors-only gate set.
- `search.prefix_K_direct`: annealing from the bit rules, since there is no lookup table
  past n = 5. Checked against the table at n = 5, all gates and line gates, same seed:
  identical traces (max difference 0). About 20–50 µs per evaluation.
- `step8_scaling.prune`: drop gates from an encoder while K stays 0.
- T_max = 24 for every n. On a line the shortest n = 5 encoder is 12 gates (BFS on the
  n = 5 lookup table with neighbor CNOTs only; 10 with all gates). Padding the 5-qubit
  code with untouched qubits keeps it perfect, so 12 is also an upper bound for n = 6, 7.

**Check 8: pass.** Every code found has K = 0 and distance 3 by brute force (all 4ⁿ Pauli
strings): 30 / 30 annealing, 9 / 9 RL, and 20 / 20 in a first annealing pass with T_max = 40.

| n | annealing, 10 seeds: found, median evaluations | RL first discovery, 3 seeds | RL learned (greedy perfect from then on) | encoder gates, annealing pruned / RL |
|---|---|---|---|---|
| 5 | 10 / 10, 223,152 | 3 / 3, 584,453 | 3 / 3, 2.33 M | 16–20 / 13–14 |
| 6 | 10 / 10, 502,296 | 3 / 3, 1,043,867 | 3 / 3, 2.58 M | 14–20 / 12–14 |
| 7 | 10 / 10, 578,988 | 3 / 3, 1,104,432 | 3 / 3, 2.22 M | 14–18 / 13–15 |

- **Past n = 5 the problem barely grows.** Of the 46 codes found at n = 6 and 7, 39 are
  the 5-qubit code plus 1 or 2 spare qubits left in a fixed state (a stabilizer of
  weight 1). The 13 found at n = 5 all have the 5-qubit code's weights. K only asks for
  distance 3, and the cheapest way to get it is to ignore the extra qubits. All 6 RL
  circuits at n = 6, 7 use only qubits 1–5. The other 7 are degenerate codes with
  weight-2 stabilizers, e.g. the 5-qubit code plus a Bell pair (XX, ZZ on qubits 6, 7).
  **No run found the Steane code** (weights 21 × wt 4 + 42 × wt 6); no found code has
  its weights.
- **RL learns at the same cost at every n**, about 2.2–2.6 M evaluations, because it
  learns the same circuit. Annealing gets more expensive (2.6× from n = 5 to 7), so
  RL-learned ÷ annealing falls from 10× to 5× to 3.8×. Three points on an easy problem:
  not enough to call a crossover.
- **RL circuits are shorter**: 12–15 gates against 14–20 for annealing after pruning.
  RL pays a gate cost, so it learns a short circuit; annealing only scores the final K.
  One RL circuit (n = 6, seed 2) has 12 gates, the n = 5 shortest.
- **Annealing depends strongly on T_max.** In the first pass with T_max = 40, the medians
  were 93,740 (n = 6) and 265,380 (n = 7), 2–5× cheaper than with T_max = 24: longer
  sequences leave more room. That pass is in `data/step8_scout40_*` and is not in the
  table, so that all methods share one T_max.

What happened on the way: no check failed. I first ran annealing with T_max = 40 to
learn encoder lengths, then saw that padding makes 12 an upper bound, and reran at 24.

What it means: going past brute force is easy here, for a dull reason: the 5-qubit
code fits inside every larger n, and K has no reason to prefer anything else. To make
n = 7 hard, and to find Steane, the objective has to ask for more, e.g. a CSS
structure (X-type and Z-type stabilizers only) or using every qubit. RL's cost stays
flat because the circuit it learns does not change with n.

### Step 9 — Figures and write-up
Not run yet.
