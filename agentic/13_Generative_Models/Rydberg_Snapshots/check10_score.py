"""Step 10 check: score the 5 x 5 transformer against the exact answer, like Check 7 for the chain.

55,447 allowed photos, the same 10,000 training photos per Delta, no photos for Delta = 0.0-0.6
(where the checkerboard order sets in). Scores for the transformer and the smoothed photo
histogram (training Delta only). Energy from the model state psi = sqrt(q), as psi.H.psi.

  python check10_score.py     # needs data/ckpt/G5_s0_ep40.pt; writes data/scores_G5.npz,
                              # figures/step10_grid.png and web/grid2d_G5.json
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import torch
from grid2d import Grid
from model import load_model
import baselines as bl

L, SEEDS, EPOCHS = 5, [0], 40
ph = np.load(f"data/photos_G{L}.npz")
ex = np.load(f"data/exact_G{L}.npz")
deltas, split, P = ph["deltas"], ph["split"], ex["p"]
g = Grid(L)
t0 = time.time()
models = [load_model(f"data/ckpt/G{L}_s{s}_ep{EPOCHS}.pt", device="mps") for s in SEEDS]


def evaluate(q, p, d):
    """KL, fidelity and observables of q (over the allowed photos) against the exact p."""
    m = p > 0
    kl = float(np.sum(p[m] * (np.log(p[m]) - np.log(q[m]))))
    F = float(np.sum(np.sqrt(p * q))) ** 2
    qn = q / q.sum()
    psi = np.sqrt(qn)
    return dict(KL=kl, F=F, leak=1.0 - q.sum(), M2=float(qn @ g.M ** 2), E=float(psi @ (g.H(d) @ psi)),
                S=g.entropy(qn))


K = len(deltas)
r = {k: np.full(K, np.nan) for k in ["S", "M2", "E0", "unseen", "hist_KL", "hist_F"]}
r.update({k: np.full((len(SEEDS), K), np.nan) for k in ["m_KL", "m_F", "m_E", "m_M2", "m_leak"]})
for k, d in enumerate(deltas):
    p = P[k]
    ex_s = evaluate(p, p, d)
    r["S"][k], r["M2"][k], r["E0"][k] = ex_s["S"], ex_s["M2"], ex_s["E"]
    for j, mdl in enumerate(models):
        s = evaluate(np.exp(mdl.logq(g.occ, d)), p, d)
        for a, b in [("m_KL", "KL"), ("m_F", "F"), ("m_E", "E"), ("m_M2", "M2"), ("m_leak", "leak")]:
            r[a][j, k] = s[b]
    if split[k] == "train":
        tr, va = ph["train"][k], ph["val"][k]
        r["unseen"][k] = 1 - p[np.unique(tr)].sum()
        s = evaluate(bl.histogram(tr, g.dim, bl.best_alpha(tr, va, g.dim)), p, d)
        r["hist_KL"][k], r["hist_F"][k] = s["KL"], s["F"]
np.savez("data/scores_G5.npz", deltas=deltas, split=split, **r)

mKL, mF = r["m_KL"].mean(0), r["m_F"].mean(0)
tr, win = split == "train", split == "window"
print(f"5 x 5 grid, {g.dim} allowed photos, {len(SEEDS)} seed(s), {time.time() - t0:.0f} s")
for name in ["train", "window", "points", "outside"]:
    sel = split == name
    print(f"  {name:8s}: model KL mean {mKL[sel].mean():.4f} (worst {mKL[sel].max():.4f}), "
          f"F mean {mF[sel].mean():.4f} (worst {mF[sel].min():.4f})")
print(f"  histogram at trained Delta: KL mean {np.nanmean(r['hist_KL']):.4f}, F mean {np.nanmean(r['hist_F']):.4f}; "
      f"model/histogram KL ratio (median over trained Delta) {np.nanmedian(mKL[tr] / r['hist_KL'][tr]):.3f}")
print(f"  exact probability on photos never seen in training: up to {np.nanmax(r['unseen']):.3f}")
relE = np.abs(r["m_E"].mean(0) - r["E0"]) / np.abs(r["E0"])
print(f"  energy from the model: worst relative error {relE[tr | win].max():.4f} (trained + window)")
print(f"  leak (mass on blockade-breaking photos): worst {r['m_leak'].max():.2e}")

# figure, matplotlib defaults
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
for a in ax:
    a.axvspan(-0.05, 0.65, color="0.9", lw=0)
ax[0].semilogy(deltas[tr], r["hist_KL"][tr], "s", ms=4, color="C1", label="photo histogram")
ax[0].semilogy(deltas, mKL, ".-", color="C0", label="transformer")
ax[0].set(xlabel="Δ / Ω", ylabel="KL from exact", title="KL (grey: no training photos)")
ax[1].plot(deltas, mF, ".-", color="C0", label="transformer")
ax[1].plot(deltas[tr], r["hist_F"][tr], "s", ms=4, color="C1", label="photo histogram")
ax[1].set(xlabel="Δ / Ω", ylabel="fidelity", title="Fidelity")
ax[2].plot(deltas, r["M2"], "k-", label="exact")
ax[2].plot(deltas, r["m_M2"].mean(0), ".", color="C0", label="transformer")
ax[2].set(xlabel="Δ / Ω", ylabel="⟨M²⟩ (checkerboard)", title="Order parameter")
for a in ax:
    a.legend()
fig.tight_layout()
fig.savefig("figures/step10_grid.png", dpi=150)

# web export: scores per Delta and a few photos (exact and drawn by the model) at three Delta
torch.manual_seed(0)
show = [-1.0, 0.3, 3.0]
photos = {}
for d in show:
    k = int(np.argmin(np.abs(deltas - d)))
    exact = g.occ[ph["val"][k][:6]].tolist()
    drawn = models[0].sample(d, 6, generator=None).cpu().numpy().tolist()
    photos[f"{d:g}"] = dict(exact=exact, model=drawn, split=str(split[k]))
out = dict(L=L, allowed=int(g.dim), seeds=SEEDS, epochs=EPOCHS, photos_per_delta=int(ph["train"].shape[1]),
           window=[float(deltas[win].min()), float(deltas[win].max())],
           deltas=[float(x) for x in deltas], split=[str(s) for s in split],
           KL=[round(float(x), 6) for x in mKL], F=[round(float(x), 6) for x in mF],
           hist_KL=[None if np.isnan(x) else round(float(x), 6) for x in r["hist_KL"]],
           hist_F=[None if np.isnan(x) else round(float(x), 6) for x in r["hist_F"]],
           M2=[round(float(x), 6) for x in r["M2"]], M2_model=[round(float(x), 6) for x in r["m_M2"].mean(0)],
           E=[round(float(x), 6) for x in r["E0"]], E_model=[round(float(x), 6) for x in r["m_E"].mean(0)],
           S=[round(float(x), 6) for x in r["S"]], unseen=[None if np.isnan(x) else round(float(x), 6) for x in r["unseen"]],
           photos=photos)
json.dump(out, open(f"web/grid2d_G{L}.json", "w"))
print("wrote data/scores_G5.npz, figures/step10_grid.png, web/grid2d_G5.json")
