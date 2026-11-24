"""Check 4: environment and non-RL baselines, n = 5, depolarizing, p = 0.05.

Run: python check4.py   (writes figures/step4_baselines.png; builds data/next_n5.npy once)
"""
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import paulis as P
import kl
import search
from env import CodeEnv

n, p, eta, T_MAX, C = 5, 0.05, 0.5, 20, 1e-3
rng = np.random.default_rng(4)
results = []


def add(name, value, ok):
    results.append((name, value, bool(ok)))


codes, keys, bad = search.load_codes(n)
d3 = np.load(f"data/codes_n{n}.npz")
nxt = search.next_table(n)
Ktab = search.K_table(n, p, eta)
gates = P.actions(n)


def circuit(i):
    out = []
    while d3["parent"][i] >= 0:
        out.append(int(d3["gate"][i]))
        i = int(d3["parent"][i])
    return out[::-1]


# ---- 1. replay a shortest perfect circuit -------------------------------------
perfect = np.nonzero(Ktab == 0)[0]
i0 = perfect[np.argmin(d3["level"][perfect])]
circ = circuit(i0)
for mode in ("A", "B"):
    env = CodeEnv(n, 1, T_MAX, p, eta, mode=mode, c=C)
    env.reset()
    total, done_at = 0.0, None
    for t, g in enumerate(circ):
        _, r, done = env.step([g])
        total += r[0]
        if done[0] and done_at is None:
            done_at = t + 1
    expect = 1 - C * len(circ) if mode == "A" else None
    add(f"1. mode {mode}: shortest perfect circuit ({len(circ)} gates) ends K = 0, done at its last gate",
        f"K = {env.K[0]:.2g}, done at {done_at}, return {total:.4f}"
        + (f" (expect {expect:.4f})" if expect is not None else ""),
        env.K[0] == 0 and done_at == len(circ) and (expect is None or np.isclose(total, expect)))

# ---- 2. env vs kl.py vs the lookup table, 1,000 random circuits ---------------
for mode in ("A", "B"):
    B = 1000
    env = CodeEnv(n, B, T_MAX, p, eta, mode=mode, c=C)
    env.reset()
    seqs = rng.integers(len(gates), size=(B, T_MAX))
    if mode == "A":                                   # some circuits press STOP early
        stop_at = rng.integers(1, T_MAX + 5, size=B)
    ret = np.zeros(B)
    sumK = np.zeros(B)
    t0 = time.time()
    for t in range(T_MAX):
        a = seqs[:, t].copy()
        if mode == "A":
            a[t >= stop_at] = env.STOP
        live = ~env.done
        _, r, _ = env.step(a)
        ret += r
        pressed_stop = (a == env.STOP) if mode == "A" else np.zeros(B, dtype=bool)
        sumK += np.where(live & ~pressed_stop, env.K, 0)
    step_time = (time.time() - t0) / T_MAX
    K_kl = kl.score(env.codes, p, eta)
    idx = search.replay(nxt, seqs)
    used = env.n_gates
    table_idx = np.where(used > 0, idx[np.arange(B), np.maximum(used - 1, 0)], 0)
    same_code = (P.pack(env.codes) == keys[table_idx]).all()
    ok = np.allclose(env.K, K_kl) and np.allclose(env.K, Ktab[table_idx]) and same_code
    if mode == "A":
        bookkeeping = np.allclose(ret, (env.K0 - env.K) / env.K0 - C * used)
    else:
        bookkeeping = np.allclose(ret, -sumK / env.K0)
    add(f"2. mode {mode}: final K, env = kl.py = table, same code (1,000 random circuits)",
        f"max |env − kl| = {np.abs(env.K - K_kl).max():.1g}; same codes: {same_code}; "
        f"return bookkeeping: {bookkeeping}", ok and bookkeeping)
print(f"env step, B = 1000: {step_time * 1e3:.1f} ms")

# ---- 3. random search ---------------------------------------------------------
N_RAND = 2_000_000
t0 = time.time()
best = search.random_search(nxt, Ktab, T_MAX, N_RAND, rng)
seqs = rng.integers(len(gates), size=(200000, T_MAX))
final_perfect = (Ktab[search.replay(nxt, seqs)[:, -1]] == 0).mean()
frac_all = len(perfect) / len(codes)
add("3. random length-20 circuits: perfect at the end / at any prefix, vs share of all codes",
    f"{final_perfect:.4%} / {(best == 0).mean():.4%} vs {frac_all:.4%}", True)
print(f"random search: {N_RAND:,} circuits in {time.time() - t0:.1f} s")

# ---- 4. simulated annealing ---------------------------------------------------
t0 = time.time()
hit, trace = search.anneal(nxt, Ktab, T_MAX, n_seeds=10, n_props=20000, rng=rng)
add("4. annealing finds a perfect code, 10 seeds",
    f"{int(np.isfinite(hit).sum())} / 10; median evaluations {np.median(hit):,.0f}",
    np.isfinite(hit).all())
print(f"annealing: {time.time() - t0:.1f} s")

# ---- 5. reward scale ----------------------------------------------------------
env = CodeEnv(n, 1, T_MAX, p, eta)
dK = np.abs(Ktab[nxt] - Ktab[:, None])
smallest = dK[dK > 1e-12].min() / env.K0[0]
add("5. K0 for the start code; smallest nonzero one-gate change in K / K0 (all 23M moves)",
    f"K0 = {env.K0[0]:.4f}; smallest step = {smallest:.4f}; c = {C} → c × T_max = {C * T_MAX}",
    np.isclose(env.K0[0], 0.054167, atol=1e-5) and C < smallest)

print("| Check | Result | Pass |\n|---|---|---|")
for name, val, ok in results:
    print(f"| {name} | {val} | {'yes' if ok else 'NO'} |")
print("\nCheck 4:", "PASS" if all(r[2] for r in results) else "FAIL")

# ---- plot: fraction of seeds with a perfect code vs evaluations -----------------
first = np.array([np.argmax(s == 0) if (s == 0).any() else np.inf
                  for s in best.reshape(10, -1)])     # 10 random-search seeds
evals_rand = (first + 1) * T_MAX
grid = np.logspace(1, np.log10(N_RAND / 10 * T_MAX), 200)
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(grid, [(evals_rand <= g).mean() for g in grid], label="random circuits")
ax.plot(grid, [(hit <= g).mean() for g in grid], label="simulated annealing")
ax.set_xscale("log")
ax.set_xlabel("evaluations (gates applied)")
ax.set_ylabel("fraction of 10 seeds with a perfect code")
ax.set_title(f"n = {n}, depolarizing, T_max = {T_MAX}")
ax.legend()
fig.tight_layout()
fig.savefig("figures/step4_baselines.png", dpi=150)
print("random-search evaluations per seed:", np.sort(evals_rand).astype(int))
print("annealing evaluations per seed:", np.sort(hit))
print("wrote figures/step4_baselines.png")
