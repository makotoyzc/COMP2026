"""Check 7: N = 25, where counting photos fails.

196,418 allowed strings, the same 10,000 training photos per Delta, the same split
(no photos at 0.4-0.9). Scores for the transformer (3 seeds), the histogram and the
product model, plus how much of the exact probability sits on strings that never
appear in the training photos.

  python check7.py          # scores every Delta, saves data/scores_N25.npz, draws the figure
"""
import time
import numpy as np
import matplotlib.pyplot as plt
from chain import Chain
from model import load_model
from scores import evaluate
import baselines as bl

N, SEEDS, EPOCHS = 25, [0, 1, 2], 40
ph = np.load(f"data/photos_N{N}.npz")
ex = np.load(f"data/exact_N{N}.npz")
deltas, split, P = ph["deltas"], ph["split"], ex["p"]
ch = Chain(N)
t0 = time.time()
models = [load_model(f"data/ckpt/N{N}_s{s}_ep{EPOCHS}.pt", device="mps") for s in SEEDS]

K = len(deltas)
r = {k: np.full(K, np.nan) for k in ["unseen", "hist_KL", "hist_F", "prod_KL", "prod_F", "E0", "hist_E", "prod_E"]}
r.update({k: np.full((len(SEEDS), K), np.nan) for k in ["m_KL", "m_F", "m_E", "m_leak"]})
for k, d in enumerate(deltas):
    p = P[k]
    r["E0"][k] = evaluate(ch, p, p, d)["E"]
    for j, m in enumerate(models):
        s = evaluate(ch, np.exp(m.logq(ch.occ, d)), p, d)
        r["m_KL"][j, k], r["m_F"][j, k], r["m_E"][j, k], r["m_leak"][j, k] = s["KL"], s["F"], s["E"], s["leak"]
    if split[k] == "train":
        tr, va = ph["train"][k], ph["val"][k]
        r["unseen"][k] = 1 - p[np.unique(tr)].sum()
        s = evaluate(ch, bl.histogram(tr, ch.dim, bl.best_alpha(tr, va, ch.dim)), p, d)
        r["hist_KL"][k], r["hist_F"][k], r["hist_E"][k] = s["KL"], s["F"], s["E"]
        s = evaluate(ch, bl.product(bl.product_marginals(tr, ch.occ), ch.occ), p, d)
        r["prod_KL"][k], r["prod_F"][k], r["prod_E"][k] = s["KL"], s["F"], s["E"]
np.savez(f"data/scores_N{N}.npz", deltas=deltas, split=split, **r)
print(f"scored {K} Delta x {len(SEEDS)} seeds + baselines, {time.time() - t0:.0f} s\n")

tr = split == "train"
mKL, mF = r["m_KL"].mean(0), r["m_F"].mean(0)
Eerr = np.abs(r["m_E"] - r["E0"]) / np.abs(r["E0"])
print(" set      Delta | unseen | model KL (seed range)      F      E err  | hist KL   F     | prod KL   F")
for k in range(K):
    if split[k] != "train" or k % 5 == 0 or abs(deltas[k] - 0.3) < 1e-9:
        print(f" {split[k]:8s} {deltas[k]:5.1f} | {r['unseen'][k]:6.3f} | {mKL[k]:.4f} "
              f"({r['m_KL'][:, k].min():.4f}-{r['m_KL'][:, k].max():.4f}) {mF[k]:.4f} {Eerr[:, k].mean():.1e} | "
              f"{r['hist_KL'][k]:6.3f} {r['hist_F'][k]:.3f} | {r['prod_KL'][k]:6.3f} {r['prod_F'][k]:.3f}")
print(f"\ntrained Delta: model KL mean {mKL[tr].mean():.4f}, hist {np.nanmean(r['hist_KL']):.3f}, "
      f"prod {np.nanmean(r['prod_KL']):.3f}; model wins at {np.sum(mKL[tr] < r['hist_KL'][tr])}/{tr.sum()} "
      f"vs hist, {np.sum(mKL[tr] < r['prod_KL'][tr])}/{tr.sum()} vs prod")
print(f"worst model F at trained Delta {mF[tr].min():.4f}; window worst KL {mKL[split == 'window'].max():.4f}, "
      f"F {mF[split == 'window'].min():.4f}; max leak {r['m_leak'].max():.1e}")

# --- figure ---
s15 = np.load("data/scores_N15.npz")
m15 = np.mean([s15[f"seed{s}_KL"] for s in SEEDS], axis=0)
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
ax[0].plot(deltas, r["m_KL"].mean(0), "o-", ms=3, color="C0", label="transformer, N = 25 (3 seeds)")
ax[0].fill_between(deltas, r["m_KL"].min(0), r["m_KL"].max(0), color="C0", alpha=0.3)
ax[0].plot(s15["deltas"], m15, "--", color="C0", alpha=0.6, label="transformer, N = 15")
ax[0].plot(deltas, r["hist_KL"], "s", ms=3, color="C1", label="histogram, N = 25")
ax[0].plot(deltas, r["prod_KL"], "^", ms=3, color="C2", label="product, N = 25")
ax[0].set_yscale("log")
ax[0].set_ylabel(r"KL(exact $\|$ model)")
ax[1].plot(deltas, r["m_F"].mean(0), "o-", ms=3, color="C0", label="transformer")
ax[1].plot(deltas, r["hist_F"], "s", ms=3, color="C1", label="histogram")
ax[1].plot(deltas, r["prod_F"], "^", ms=3, color="C2", label="product")
ax[1].set_ylabel(r"fidelity $F$")
ax[2].plot(deltas, r["unseen"], "o", ms=3, color="k")
ax[2].set_ylabel("exact probability on strings\nnever seen in the 10,000 photos")
for a in ax:
    a.axvspan(0.35, 0.95, color="0.85", zorder=0)
    a.set_xlabel(r"$\Delta/\Omega$ (grey: no photos)")
ax[0].legend(fontsize=8)
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig("figures/step7_bigN.png", dpi=120)
