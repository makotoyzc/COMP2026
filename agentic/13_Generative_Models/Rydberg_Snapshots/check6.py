"""Check 6 (first part): the trained models at Delta values with no photos at all.

- held-out window 0.4-0.9 (across the transition), held-out points -0.5, 2.0, 3.0,
  outside 4.2, 4.5, 5.0 (extrapolation);
- model evaluated on a fine 0.05 grid from -1 to 5, so the curve through the window is
  the model's own guess, not a line drawn between trained points;
- baselines that need no photos at the target Delta (photos only, from trained Delta):
  product with each atom's marginal interpolated linearly in Delta (held constant
  past 4.0), and the histogram from the nearest trained Delta.
"""
import numpy as np
import matplotlib.pyplot as plt
from chain import Chain
from model import load_model
from scores import evaluate
import baselines as bl

SEEDS, EPOCHS = [0, 1, 2], 40
ph = np.load("data/photos_N15.npz")
deltas, split = ph["deltas"], ph["split"]
ch = Chain(15)
tr_k = np.nonzero(split == "train")[0]
D_tr = deltas[tr_k]
marg_tr = np.array([bl.product_marginals(ph["train"][k], ch.occ) for k in tr_k])   # (42, 15)

fine = np.round(np.arange(-1.0, 5.0001, 0.05), 4)
models = [load_model(f"data/ckpt/N15_s{s}_ep{EPOCHS}.pt", device="mps") for s in SEEDS]
keys = ["KL", "F", "M2", "E"]
res = {f"m_{k}": np.zeros((len(SEEDS), len(fine))) for k in keys}
res.update({f"{b}_{k}": np.full(len(fine), np.nan) for b in ["ex", "pi", "hn"] for k in keys})
for i, d in enumerate(fine):
    p = ch.p(d)
    p /= p.sum()
    se = evaluate(ch, p, p, d)
    for k in keys:
        res[f"ex_{k}"][i] = se[k]
    for j, m in enumerate(models):
        s = evaluate(ch, np.exp(m.logq(ch.occ, d)), p, d)
        for k in keys:
            res[f"m_{k}"][j, i] = s[k]
    # interpolated product
    marg = np.array([np.interp(d, D_tr, marg_tr[:, a]) for a in range(15)])
    s = evaluate(ch, bl.product(marg, ch.occ), p, d)
    for k in keys:
        res[f"pi_{k}"][i] = s[k]
    # histogram of the nearest trained Delta
    kn = tr_k[np.argmin(np.abs(D_tr - d))]
    trn, van = ph["train"][kn], ph["val"][kn]
    s = evaluate(ch, bl.histogram(trn, ch.dim, bl.best_alpha(trn, van, ch.dim)), p, d)
    for k in keys:
        res[f"hn_{k}"][i] = s[k]
np.savez("data/step6_fine.npz", fine=fine, **res)

# --- table at the Delta values that had no photos ---
print(" set      Delta | model KL (seeds)         F      | interp-product KL  F | nearest-hist KL  F | model E err")
for k in np.nonzero(split != "train")[0]:
    d = deltas[k]
    i = np.argmin(np.abs(fine - d))
    kl, F = res["m_KL"][:, i], res["m_F"][:, i]
    Ee = np.abs(res["m_E"][:, i] - res["ex_E"][i]) / abs(res["ex_E"][i])
    print(f" {split[k]:8s} {d:4.1f} | {kl.mean():.4f} ({kl.min():.4f}-{kl.max():.4f}) {F.mean():.4f} | "
          f"{res['pi_KL'][i]:8.4f} {res['pi_F'][i]:.4f} | {res['hn_KL'][i]:8.4f} {res['hn_F'][i]:.4f} | {Ee.mean():.1e}")
w = (fine >= 0.35) & (fine <= 0.95)
print(f"\nwindow (fine grid 0.35-0.95): model KL mean {res['m_KL'][:, w].mean():.4f}, max "
      f"{res['m_KL'][:, w].mean(0).max():.4f} at {fine[w][res['m_KL'][:, w].mean(0).argmax()]}; "
      f"F min {res['m_F'][:, w].mean(0).min():.4f}")
print(f"  interp-product KL mean {res['pi_KL'][w].mean():.3f}; nearest-hist KL mean {res['hn_KL'][w].mean():.3f}")

# --- figure ---
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
for a, key, lab in zip(ax, ["KL", "F", "M2"], [r"KL(exact $\|$ model)", r"fidelity $F$", r"$\langle M^2\rangle$"]):
    v = res[f"m_{key}"]
    a.plot(fine, v.mean(0), "-", color="C0", label="transformer (3 seeds)")
    a.fill_between(fine, v.min(0), v.max(0), color="C0", alpha=0.3)
    if key == "M2":
        a.plot(fine, res["ex_M2"], "k--", label="exact")
    a.plot(fine, res[f"pi_{key}"], ":", color="C2", label="product, marginals interpolated in Δ")
    a.plot(fine, res[f"hn_{key}"], ":", color="C1", label="histogram of nearest trained Δ")
    a.axvspan(0.35, 0.95, color="0.85", zorder=0, label="held-out window")
    a.axvspan(4.05, 5.0, color="0.93", zorder=0, label="outside training range")
    for d in [-0.5, 2.0, 3.0]:
        a.axvline(d, color="0.6", lw=0.8, ls="--")
    a.set_xlabel(r"$\Delta/\Omega$ (dashed lines: held-out points)")
    a.set_ylabel(lab)
ax[0].set_yscale("log")
ax[1].set_ylim(0.9, 1.002)
ax[2].set_xlim(-0.2, 1.6)
ax[2].set_title("zoom on the transition", fontsize=9)
ax[0].legend(fontsize=7)
fig.tight_layout()
fig.savefig("figures/step6_heldout.png", dpi=120)
