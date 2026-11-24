"""Check 5 and Step 5 plots, from data/step5_*.npz.

Run: python step5_report.py   (writes figures/step5_learning.png, figures/step5_found_code.png)
"""
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, to_rgb

import paulis as P
import kl
import search

runs = {}
for f in sorted(glob.glob("data/step5_*.npz")):
    d = dict(np.load(f))
    runs[f[len("data/step5_"):-4]] = d

tables = {}


def label(variant):
    """'A_bonus1' -> 'A + bonus 1', 'A_log_eps0.001' -> 'A + log, ε = 0.001'."""
    return variant.replace("_bonus", " + bonus ").replace("_log_eps", " + log, ε = ")


def table(n, eta):
    if (n, eta) not in tables:
        codes, keys, _ = search.load_codes(n)
        level = np.load(f"data/codes_n{n}.npz")["level"]
        tables[(n, eta)] = (codes, search.next_table(n), search.K_table(n, 0.05, eta), level)
    return tables[(n, eta)]


def analyse(d):
    """Replay the greedy circuit on the lookup table, the way env.py ends episodes."""
    n, eta, mode, T_max = int(d["n"]), float(d["eta"]), str(d["mode"]), int(d["T_max"])
    codes, nxt, Ktab, level = table(n, eta)
    n_gates = len(P.actions(n))
    idx, used, trivial = 0, 0, 0
    for a in d["final_actions"]:
        if mode == "A" and a == n_gates:                 # STOP
            break
        new = nxt[idx, a]
        trivial += new == idx
        idx, used = new, used + 1
        if Ktab[idx] == 0 or used == T_max:
            break
    return dict(code=idx, K=Ktab[idx], used=used, trivial=int(trivial), shortest=int(level[idx]),
                is_best=Ktab[idx] <= float(d["Kstar"]) * (1 + 1e-6) + 1e-12)


rows = []
for tag, d in runs.items():
    a = analyse(d)
    rows.append((tag, a))
    assert np.isclose(a["K"], float(d["final_K"])), tag      # table replay = env

print("| run | greedy K | K* | best? | gates | trivial | shortest encoder | first hit (evals) |")
print("|---|---|---|---|---|---|---|---|")
for tag, a in rows:
    d = runs[tag]
    print(f"| {tag} | {a['K']:.5f} | {float(d['Kstar']):.5f} | {'yes' if a['is_best'] else 'no'} | "
          f"{a['used']} | {a['trivial']} | {a['shortest']} | {int(d['first_hit']):,} |")

# ---- Check 5 ------------------------------------------------------------------
results = []
add = lambda name, val, ok: results.append((name, val, bool(ok)))
part_a = [a for t, a in rows if t.startswith("n3_a")]
d3 = np.load("data/codes_n3.npz")
add("1. warm-up (n = 3, Z-only): greedy ends at K = 0 on a code in Step 3's perfect list",
    f"{sum(a['K'] == 0 for a in part_a)} / {len(part_a)} runs", all(a["K"] == 0 for a in part_a))
n5 = [(t, a) for t, a in rows if t.startswith("n5")]
CHOSEN = "n5_c_A_bonus1"       # plain A and B got stuck at K/K0 = 0.02 (Step 5 update)
for t, a in n5:
    M = table(5, 0.5)[0][a["code"]]
    d = kl.distance(M) if a["K"] == 0 else None
    G = P.group(M)
    w = sorted(((G[:, :5] | G[:, 5:]).sum(1)).tolist())
    ok = a["K"] == 0 and d == 3 and w == [0] + [4] * 15
    chosen = t.startswith(CHOSEN)
    add(f"2. {t}: greedy ends at K = 0, d = 3, weights 1 + 15 × 4"
        + ("" if chosen else " (other reward, info only)"),
        f"K = {a['K']:.2g}, d = {d}, weights ok: {w == [0] + [4] * 15}", ok or not chosen)
add("3. no greedy circuit is shorter than Step 3's shortest encoder for its code",
    f"min (gates − shortest) = {min(a['used'] - a['shortest'] for _, a in rows)}",
    all(a["used"] >= a["shortest"] for _, a in rows))
print("\n| Check | Result | Pass |\n|---|---|---|")
for name, val, ok in results:
    mark = "info" if "info only" in name else ("yes" if ok else "NO")
    print(f"| {name} | {val} | {mark} |")
print("\nCheck 5:", "PASS" if all(r[2] for r in results) else "FAIL (see table)")

# ---- learning curves ----------------------------------------------------------
parts = [("n3_a", "(a) n = 3, Z-only"), ("n3_b", "(b) n = 3, depolarizing"),
         ("n5_c", "(c) n = 5, depolarizing")]
fig, axes = plt.subplots(2, 3, figsize=(14, 6.5), sharex="col")
for j, (pre, title) in enumerate(parts):
    for tag, d in runs.items():
        if not tag.startswith(pre):
            continue
        variant = tag[len(pre) + 1:tag.rindex("_s")]           # A, B, A_bonus1, A_log0.001
        col = {"A": "C0", "B": "C1", "A_bonus1": "C2", "A_log_eps0.001": "C3"}[variant]
        ep = (d["update"] + 1) * 256
        lab = f"reward {label(variant)}" if tag.endswith("s0") else None
        axes[0, j].plot(ep, d["mean_final_K"], color=col, lw=1, label=lab)
        axes[1, j].plot(ep, d["success"], color=col, lw=1, label=lab)
    d0 = next(d for t, d in runs.items() if t.startswith(pre))
    K_start = table(int(d0["n"]), float(d0["eta"]))[2][0]          # code 0 = start code
    axes[0, j].axhline(float(d0["Kstar"]) / K_start, color="0.5", ls=":", lw=1,
                       label="best possible, K*/K₀")
    axes[0, j].set_title(title)
    axes[0, j].set_ylabel("mean final K / K₀")
    axes[1, j].set_ylabel("fraction of episodes reaching K*")
    axes[1, j].set_xlabel("training episodes")
    axes[0, j].legend()
    axes[0, j].set_ylim(bottom=0)
    axes[1, j].set_ylim(-0.02, 1.02)
fig.suptitle("Step 5: learning curves (each line one seed; 256 episodes per update)")
fig.tight_layout()
fig.savefig("figures/step5_learning.png", dpi=150)
print("wrote figures/step5_learning.png")

# ---- the n = 5 code found -----------------------------------------------------
found = [(t, a) for t, a in n5 if a["K"] == 0]
if found:
    t, a = found[0]
    d = runs[t]
    M = table(5, 0.5)[0][a["code"]]
    gates = P.actions(5)
    acts = [gates[g] for g in d["final_actions"][:a["used"]]]
    names = [f"{g[0]}{g[1] + 1}" if g[0] != "CNOT" else f"CNOT{g[1] + 1}{g[2] + 1}" for g in acts]
    cmap = ListedColormap([(1, 1, 1), to_rgb("C0"), to_rgb("C1"), to_rgb("C2")])
    idx = np.choose(M[:, :5] + 2 * M[:, 5:], [0, 1, 3, 2])
    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.imshow(idx, cmap=cmap, vmin=0, vmax=3)
    for (r, c), v in np.ndenumerate(idx):
        if v:
            ax.text(c, r, "IXYZ"[v], ha="center", va="center", color="w", fontweight="bold")
    ax.set_xticks(range(5), [str(q + 1) for q in range(5)])
    ax.set_yticks(range(4), [f"g{r + 1}" for r in range(4)])
    ax.set_xlabel("qubit")
    ax.set_title(f"found by the agent ({t}): K = 0, d = 3")
    lines = [" ".join(names[i:i + 6]) for i in range(0, len(names), 6)]
    fig.text(0.5, 0.01, f"{a['used']}-gate circuit: " + "\n".join(lines), ha="center",
             va="bottom", fontsize=9)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig("figures/step5_found_code.png", dpi=150)
    print("wrote figures/step5_found_code.png")
