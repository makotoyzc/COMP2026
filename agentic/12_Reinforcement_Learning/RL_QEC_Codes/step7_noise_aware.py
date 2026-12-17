"""Step 7: one noise-aware agent for every (eta, p).

    python step7_noise_aware.py N MODE MINUTES [log=1e-3]   # train + test, e.g. 4 A 5 log=1e-3
    python step7_noise_aware.py N MODE MINUTES log=1e-6 seed=1 [xside=0.5]
                                       # added 12/16: a seed, and a fraction of episodes drawn
                                       # from X-heavy noise (eta <= 0.1); tag ends _s{seed}_m{min}
    python step7_noise_aware.py N plot TAG                  # test + plot a saved net

The log reward is used because there is no perfect code at n = 4, so a K = 0 bonus
never pays, and a bonus for reaching K* would hand the agent the answer key.

Training: each episode draws (eta, p) from a small set; the agent sees log10 eta and
log10 p as two extra inputs. Test: a fine eta grid (mostly unseen) at p = 0.01, 0.05,
0.1 (seen) and 0.03 (unseen). Truth: Step 3's best possible K*(eta, p) and best class.
"""
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import agent
import kl
import search
from env import CodeEnv

TRAIN_ETA = [1e-3, 1e-2, 0.1, 0.5, 3.0, 30.0, 1e3]
TRAIN_P = [0.01, 0.05, 0.1]
TEST_ETA = np.logspace(-3, 4, 29)
TEST_P = [0.01, 0.03, 0.05, 0.1]


class Truth:
    """K*(p, eta), the best class, and T_max from the full code list (Step 3)."""

    def __init__(self, n):
        self.n = n
        _, _, self.bad = search.load_codes(n)
        self.level = np.load(f"data/codes_n{n}.npz")["level"]
        self.cls = kl.code_class(self.bad, n)

    def K(self, p, eta):
        return self.bad @ kl.error_pairs(self.n, p, eta)[1]

    def best(self, p, eta):
        K = self.K(p, eta)
        is_best = K <= K.min() * (1 + 1e-9) if K.min() > 0 else K == 0   # relative only
        return K.min(), np.unique(self.cls[is_best], axis=0), int(self.level[is_best].min())


def run(n, mode, minutes, tag, opts, seed=0, xside=0.0):
    truth = Truth(n)
    combos = [(p, e) for p in TRAIN_P for e in TRAIN_ETA]
    Kstar = {c: truth.best(*c)[0] for c in combos}
    T_max = 2 * max(truth.best(*c)[2] for c in combos)
    print(f"n = {n}: T_max = {T_max}, {len(combos)} training noise models", flush=True)
    B = 256
    env = CodeEnv(n, B, T_max, 0.05, 0.5, mode=mode, noise_aware=True, **opts)

    xs = [i for i, c in enumerate(combos) if c[1] <= 0.1]   # X-heavy training noise

    def draw(env, rng):
        pick = rng.integers(len(combos), size=B)
        if xside:                                             # oversample the X side
            swap = rng.random(B) < xside
            pick[swap] = rng.choice(xs, size=int(swap.sum()))
        env.set_noise([combos[i][0] for i in pick], [combos[i][1] for i in pick])
        env.target = np.array([Kstar[combos[i]] for i in pick])

    net, log = agent.train(env, 10_000_000, seed=seed, target=None, on_reset=draw,
                           gamma=1.0 if mode == "A" else 0.99, log_every=50,
                           time_limit=60 * minutes, save_path=f"data/step7_{tag}.pt")
    np.savez(f"data/step7_{tag}_log.npz", **{k: v for k, v in log.items()
                                                    if k != "first_hit"}, T_max=T_max)
    return net, T_max


def test(n, mode, tag, net=None, T_max=None):
    truth = Truth(n)
    if net is None:
        T_max = int(np.load(f"data/step7_{tag}_log.npz")["T_max"])
        env = CodeEnv(n, 1, T_max, 0.05, 0.5, mode=mode, noise_aware=True)
        net = agent.Net(env.reset().shape[1], env.n_actions)
        net.load_state_dict(torch.load(f"data/step7_{tag}.pt"))
    grid = [(p, e) for p in TEST_P for e in TEST_ETA]
    env = CodeEnv(n, len(grid), T_max, [g[0] for g in grid], [g[1] for g in grid],
                  mode=mode, noise_aware=True)
    K_agent, gates, _ = agent.greedy_run(net, env)
    codes, keys, _ = search.load_codes(n)
    order = np.argsort(keys)
    import paulis as P
    idx = order[np.searchsorted(keys, P.pack(env.codes), sorter=order)]
    rows = []
    for (p, e), Ka, i, g in zip(grid, K_agent, idx, gates):
        Ks, best_cls, _ = truth.best(p, e)
        rows.append(dict(p=p, eta=e, K=Ka, Kstar=Ks, cls=tuple(int(x) for x in truth.cls[i]),
                         gates=g, best_cls=[tuple(int(x) for x in b) for b in best_cls],
                         seen=(p in TRAIN_P) and any(np.isclose(e, TRAIN_ETA))))
    return rows


def report(n, rows, tag):
    import json
    with open(f"data/step7_{tag}_test.json", "w") as f:      # the test table, for comparing runs
        json.dump(rows, f, default=lambda o: o.item())   # numpy numbers -> plain
    ratio = lambda r: r["K"] / r["Kstar"] if r["Kstar"] > 0 else (1.0 if r["K"] == 0 else np.inf)
    seen = [r for r in rows if r["seen"]]
    unseen = [r for r in rows if not r["seen"]]
    within = lambda rs: sum(ratio(r) <= 1.1 for r in rs)
    print(f"\nCheck 7, {tag}")
    print(f"  1. K within 10% of K* at training noise: {within(seen)} / {len(seen)}")
    print(f"  2. same at unseen noise:                 {within(unseen)} / {len(unseen)}")
    print(f"     exact best class: seen {sum(r['cls'] in r['best_cls'] for r in seen)} / "
          f"{len(seen)}, unseen {sum(r['cls'] in r['best_cls'] for r in unseen)} / {len(unseen)}")
    for p in TEST_P:
        rs = [r for r in rows if r["p"] == p]
        line = " ".join("✓" if r["cls"] in r["best_cls"] else ("~" if ratio(r) <= 1.1 else "✗")
                        for r in rs)
        print(f"  p = {p:<5}: {line}")
    print("  (✓ best class, ~ within 10% of K*, ✗ worse; eta from 1e-3 to 1e4, left to right)")

    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1]})
    classes = sorted({c for r in rows for c in [r["cls"]] + r["best_cls"]})
    for j, p in enumerate(TEST_P):
        rs = [r for r in rows if r["p"] == p]
        e = np.array([r["eta"] for r in rs])
        col = f"C{j}"
        axes[0].plot(e, [r["Kstar"] for r in rs], color=col, lw=1,
                     label=f"K*, p = {p}" + ("" if p in TRAIN_P else " (unseen p)"))
        for r in rs:
            axes[0].plot(r["eta"], max(r["K"], 1e-8), "o", color=col, ms=5,
                         mfc=col if r["seen"] else "none")
            axes[1].plot(r["eta"], classes.index(r["cls"]) + 0.15 * (j - 1.5), "o", color=col,
                         ms=4, mfc=col if r["seen"] else "none")
            for b in r["best_cls"]:
                axes[1].plot(r["eta"], classes.index(b), "_", color="0.4", ms=9)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("K of the agent's code (points)\nbest possible K* (lines)")
    axes[0].set_title(f"one noise-aware agent, n = {n}  (filled = training noise, open = unseen)")
    axes[0].legend(fontsize=8)
    axes[1].set_yticks(range(len(classes)), [str(c) for c in classes], fontsize=8)
    axes[1].set_ylabel("code class: bad pairs\n(I,x) (I,z) (x,x) (x,z) (z,z)\ngrey = best")
    axes[1].set_xlabel("noise bias η = p_Z / (p_X + p_Y)")
    fig.tight_layout()
    name = f"figures/step7_{tag}.png" if "_s" in tag else f"figures/step7_noise_aware_n{n}.png"
    fig.savefig(name, dpi=150)
    print(f"wrote {name} ({tag})")


if __name__ == "__main__":
    torch.set_num_threads(3)
    n = int(sys.argv[1])
    if sys.argv[2] == "plot":
        tag = sys.argv[3]
        report(n, test(n, tag.split("_")[1][0], tag), tag)
    else:
        mode, minutes = sys.argv[2], float(sys.argv[3])
        names = {"bonus": "bonus", "log": "log_eps"}
        kv = dict(a.split("=") for a in sys.argv[4:])
        seed, xside = kv.pop("seed", None), float(kv.pop("xside", 0))
        opts = {names[k]: float(v) for k, v in kv.items()}
        tag = f"n{n}_{mode}" + "".join(f"_{k}{v:g}" for k, v in opts.items())
        if xside:
            tag += f"_x{xside:g}"
        if seed is not None:                                  # new runs: own files per seed
            tag += f"_s{seed}_m{minutes:g}"
        net, T_max = run(n, mode, minutes, tag, opts, seed=int(seed or 0), xside=xside)
        report(n, test(n, mode, tag, net, T_max), tag)
