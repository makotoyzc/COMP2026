"""Check 4: training curves vs the entropy floor, KL >= 0 at every Delta, normalization,
and no memorizing (train vs val loss at the end)."""
import json
import numpy as np
import matplotlib.pyplot as plt
from chain import Chain
from model import load_model

SEEDS, EPOCHS = [0, 1, 2], 40
ph = np.load("data/photos_N15.npz")
ex = np.load("data/exact_N15.npz")
deltas, split, P = ph["deltas"], ph["split"], ex["p"]
ch = Chain(15)
tr_k = np.nonzero(split == "train")[0]
S = np.array([ch.entropy(p) for p in P])
full = ((np.arange(2 ** 15)[:, None] >> np.arange(15)) & 1).astype(np.int8)   # all 32,768 strings


def report(name, ok, detail):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    return ok


oks = []
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for s in SEEDS:
    log = json.load(open(f"data/ckpt/N15_s{s}_log.json"))
    ep = [r["epoch"] for r in log]
    l1, = ax[0].plot(ep, [r["train"] for r in log], "--", label=f"seed {s} train")
    ax[0].plot(ep, [r["val"] for r in log], "-", color=l1.get_color(), label=f"seed {s} val")
    ax[1].semilogy(ep, [r["kl_train"] for r in log], "-", color=l1.get_color(), label=f"seed {s}")
ax[0].axhline(log[0]["floor"], color="k", lw=1, label=r"floor: mean $S(\Delta)$")
ax[0].set_ylim(log[0]["floor"] - 0.02, log[0]["floor"] + 0.15)
ax[0].set_ylabel("loss = −log p per photo (nats), mean over trained Δ")
ax[1].set_ylabel("exact KL, mean over trained Δ")
for a in ax:
    a.set_xlabel("epoch")
    a.legend(fontsize=8)
fig.tight_layout()
fig.savefig("figures/step4_loss.png", dpi=120)

print(" seed | val - floor | exact KL (train Δ) | min KL over all Δ | sum q (all 2^15) | train - val NLL (z)")
for s in SEEDS:
    m = load_model(f"data/ckpt/N15_s{s}_ep{EPOCHS}.pt")
    kl = np.zeros(len(deltas))
    for k, d in enumerate(deltas):
        lq = m.logq(ch.occ, d)
        kl[k] = np.sum(P[k] * (np.log(P[k]) - lq))
    sums = [np.exp(m.logq(full, d)).sum() for d in [-1.0, 0.6, 4.0, 5.0]]
    gap_z = []
    val_minus_S, ce_minus_S = [], []
    for k in tr_k:
        d = deltas[k]
        lq_tr = m.logq(ch.occ[ph["train"][k]], d)
        lq_va = m.logq(ch.occ[ph["val"][k]], d)
        se = np.sqrt(lq_tr.var() / len(lq_tr) + lq_va.var() / len(lq_va))
        gap_z.append((-lq_tr.mean() + lq_va.mean()) / se)
        val_minus_S.append(-lq_va.mean() - S[k])
    gap_z = np.array(gap_z)
    print(f"  {s}   |  {np.mean(val_minus_S):+.4f}    |  {kl[tr_k].mean():.4f}           | "
          f"{kl.min():.2e}          | {min(sums):.6f}..{max(sums):.6f} | "
          f"mean z {gap_z.mean():+.2f}, worst {gap_z.min():+.1f}")
    oks.append(report(f"seed {s}: KL > 0 at all 54 Δ", kl.min() > 0, f"min {kl.min():.2e}"))
    oks.append(report(f"seed {s}: sum of q over all 2^15 strings = 1", max(abs(x - 1) for x in sums) < 1e-4,
                      ", ".join(f"{x:.6f}" for x in sums)))
    # memorizing would make train NLL lower than val NLL at most Delta: mean z << 0
    oks.append(report(f"seed {s}: no memorizing (train - val NLL)", gap_z.mean() > -2,
                      f"mean z over 42 Δ = {gap_z.mean():+.2f}"))
    np.save(f"data/ckpt/N15_s{s}_kl_all.npy", kl)
print(f"{sum(oks)}/{len(oks)} pass")
