"""Step 6: RL vs search on the same budget (one gate applied = one evaluation).

    python step6_compare.py 3        # compute n = 3 (seconds), save data/step6_n3.npz, plot
    python step6_compare.py 5        # compute n = 5, save, plot
    python step6_compare.py plot     # plot whatever is saved

Curves, 10 seeds each, "found" = a code with K <= K* (Step 3's best possible K):
    random circuits       independent random gate sequences of length T_max
    simulated annealing   search.anneal
    RL, first discovery   evaluations until any training episode first reaches K*
    RL, learned           evaluations until the greedy policy reaches K* and keeps it
                          (from the Step 5 runs; fewer seeds)
"""
import glob
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import agent
import search
from env import CodeEnv
from step5_train import setup, P_ERR

label = lambda v: v.replace("_bonus", " + bonus ").replace("_log_eps", " + log, ε = ")

ETA, SEEDS = 0.5, 10


def compute(n):
    Kstar, T_max = setup(n, ETA)
    nxt, Ktab = search.next_table(n), search.K_table(n, P_ERR, ETA)
    goal = Kstar * (1 + 1e-6) + 1e-12
    rng = np.random.default_rng(6)
    # random circuits: 10 independent streams
    per_seed = 200_000 if n == 5 else 2_000
    best = search.random_search(nxt, Ktab, T_max, SEEDS * per_seed, rng).reshape(SEEDS, -1)
    rand = np.array([(np.argmax(b <= goal) + 1) * T_max if (b <= goal).any() else np.inf
                     for b in best])
    # annealing
    ann, _ = search.anneal(nxt, Ktab, T_max, SEEDS, 20000 if n == 5 else 2000, rng, target=Kstar)
    # RL, first discovery (reward A, stop at the first success)
    disc = []
    for s in range(SEEDS):
        env = CodeEnv(n, 256, T_max, P_ERR, ETA, mode="A")
        _, log = agent.train(env, 10_000, seed=100 + s, target=Kstar, stop_at_hit=True,
                             time_limit=120, verbose=False)
        disc.append(np.inf if log["first_hit"] is None else log["first_hit"])
        print(f"  n = {n}: RL seed {s}: first hit after {disc[-1]} evaluations", flush=True)
    np.savez(f"data/step6_n{n}.npz", rand=rand, ann=ann, disc=np.array(disc), Kstar=Kstar,
             T_max=T_max)


def learned(n):
    """Evaluations until the greedy policy reaches K* and stays there, per Step 5 run."""
    out = {}
    pre = "n3_b" if n == 3 else "n5_c"
    for f in sorted(glob.glob(f"data/step5_{pre}_*.npz")):
        d = np.load(f)
        variant = f[len(f"data/step5_{pre}_"):f.rindex("_s")]    # A, B, A_bonus1, ...
        ok = d["greedy_K"] <= float(d["Kstar"]) * (1 + 1e-6) + 1e-12
        later_all = np.flip(np.cumprod(np.flip(ok)))     # ok from here to the end
        e = d["evals"][np.argmax(later_all)] if later_all.any() else np.inf
        out.setdefault(variant, []).append(e)
    return out


def plot():
    ns = [n for n in (3, 5) if glob.glob(f"data/step6_n{n}.npz")]
    fig, axes = plt.subplots(1, len(ns), figsize=(6.5 * len(ns), 5.6), squeeze=False)
    for ax, n in zip(axes[0], ns):
        d = np.load(f"data/step6_n{n}.npz")
        L = learned(n)
        curves = [("random circuits", d["rand"], "-"), ("simulated annealing", d["ann"], "-"),
                  ("RL, first discovery (reward A)", d["disc"], "-")]
        curves += [(f"RL, learned (reward {label(m)}, {len(v)} seed"
                    f"{'s' if len(v) > 1 else ''})", np.array(v), "--")
                   for m, v in L.items() if v]
        finite = np.concatenate([c[1][np.isfinite(c[1])] for c in curves])
        grid = np.logspace(np.log10(max(finite.min() / 2, 1)), np.log10(finite.max() * 2), 300)
        print(f"\nn = {n}, K* = {float(d['Kstar']):.5f}, T_max = {int(d['T_max'])}")
        for name, v, ls in curves:
            if np.isinf(v).all():
                name += ": never, in 5 min"
            ax.plot(grid, [(v <= g).mean() for g in grid], ls, label=name)
            fin = v[np.isfinite(v)]
            print(f"  {name:40s} found {len(fin)}/{len(v)}, median "
                  f"{np.median(v):,.0f} evaluations")
        ax.set_xscale("log")
        ax.set_xlabel("evaluations (gates applied)")
        ax.set_ylabel("fraction of seeds that reached K*")
        what = "a perfect code" if float(d["Kstar"]) == 0 else f"the best code (K* = {float(d['Kstar']):.4f})"
        ax.set_title(f"n = {n}, depolarizing: finding {what}")
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    fig.tight_layout()
    fig.savefig("figures/step6_compare.png", dpi=150)
    print("wrote figures/step6_compare.png")


if __name__ == "__main__":
    torch.set_num_threads(2)
    for arg in sys.argv[1:]:
        if arg != "plot":
            compute(int(arg))
    plot()
