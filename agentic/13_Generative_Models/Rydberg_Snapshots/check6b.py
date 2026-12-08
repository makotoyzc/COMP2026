"""Check 6 (second part): how wide can the gap in the data be?

Models trained with no photos at Delta 0.5-0.7, 0.4-0.9 (the original Step 4 models)
and 0.2-1.1, 3 seeds each, all scored on a fine 0.05 grid. The "gap" is the distance
between the nearest trained Delta on either side: 0.4, 0.7 and 1.1. Baseline: the product model with each atom's marginal interpolated in Delta
from the same training Delta values (photos only).
"""
import numpy as np
import matplotlib.pyplot as plt
from chain import Chain
from model import load_model
from scores import evaluate
import baselines as bl

SEEDS, EPOCHS = [0, 1, 2], 40
WIDTHS = {0.4: (0.5, 0.7), 0.7: (0.4, 0.9), 1.1: (0.2, 1.1)}     # gap: Delta values left out
TAGS = {0.4: "N15_w0.2", 0.7: "N15", 1.1: "N15_w1.0"}
ph = np.load("data/photos_N15.npz")
deltas, split = ph["deltas"], ph["split"]
ch = Chain(15)
fine = np.round(np.arange(-1.0, 2.0001, 0.05), 4)
P = []
for d in fine:
    p = ch.p(d)
    P.append(p / p.sum())
ex_M2 = np.array([ch.M2(p) for p in P])

res = {}
for w, (lo, hi) in WIDTHS.items():
    trainable = np.isin(split, ["train", "window"])
    out = (deltas >= lo - 1e-9) & (deltas <= hi + 1e-9)
    tr_k = np.nonzero(trainable & ~out)[0]
    marg = np.array([bl.product_marginals(ph["train"][k], ch.occ) for k in tr_k])
    models = [load_model(f"data/ckpt/{TAGS[w]}_s{s}_ep{EPOCHS}.pt", device="mps") for s in SEEDS]
    KL, F, M2 = (np.zeros((len(SEEDS), len(fine))) for _ in range(3))
    piKL, piF = np.zeros(len(fine)), np.zeros(len(fine))
    for i, d in enumerate(fine):
        for j, m in enumerate(models):
            s = evaluate(ch, np.exp(m.logq(ch.occ, d)), P[i], d)
            KL[j, i], F[j, i], M2[j, i] = s["KL"], s["F"], s["M2"]
        mi = np.array([np.interp(d, deltas[tr_k], marg[:, a]) for a in range(15)])
        s = evaluate(ch, bl.product(mi, ch.occ), P[i], d)
        piKL[i], piF[i] = s["KL"], s["F"]
    res[w] = dict(KL=KL, F=F, M2=M2, piKL=piKL, piF=piF, lo=lo, hi=hi)
    inw = (fine >= lo - 0.05 - 1e-9) & (fine <= hi + 0.05 + 1e-9)   # gap between trained Delta
    k = np.argmax(KL.mean(0) * inw)
    print(f"gap {w}: no photos at Delta {lo}-{hi}; worst model KL in gap {KL.mean(0)[k]:.4f} "
          f"(seeds {KL[:, k].min():.4f}-{KL[:, k].max():.4f}) at Delta {fine[k]}, F {F.mean(0)[k]:.4f}; "
          f"interp-product worst KL {piKL[inw].max():.3f}; "
          f"trained-Delta KL mean {KL.mean(0)[~inw & (fine >= -1) & (fine <= 2)].mean():.4f}")

np.savez("data/step6b_widths.npz", fine=fine, ex_M2=ex_M2,
         **{f"w{w}_{k}": v for w, r in res.items() for k, v in r.items()})

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
for c, (w, r) in zip(["C0", "C1", "C3"], res.items()):
    lab = f"no photos at {r['lo']}–{r['hi']} (gap {w})"
    for a, key in zip(ax[:2], ["KL", "F"]):
        a.plot(fine, r[key].mean(0), "-", color=c, label=lab)
        a.fill_between(fine, r[key].min(0), r[key].max(0), color=c, alpha=0.25)
        a.axvspan(r["lo"] - 0.05, r["hi"] + 0.05, color=c, alpha=0.07, zorder=0)
    ax[2].plot(fine, r["M2"].mean(0), "-", color=c, label=lab)
ax[2].plot(fine, ex_M2, "k--", label="exact")
ax[0].set_yscale("log")
ax[0].set_ylabel(r"KL(exact $\|$ model)")
ax[1].set_ylabel(r"fidelity $F$")
ax[2].set_ylabel(r"$\langle M^2\rangle$")
ax[2].set_xlim(-0.3, 1.6)
for a in ax:
    a.set_xlabel(r"$\Delta/\Omega$")
ax[0].legend(fontsize=8)
ax[2].legend(fontsize=8)
fig.tight_layout()
fig.savefig("figures/step6b_widths.png", dpi=120)
