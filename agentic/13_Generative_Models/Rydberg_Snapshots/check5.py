"""Check 5: the model at the trained Delta values, vs histogram, product and exact."""
import numpy as np
import matplotlib.pyplot as plt

z = np.load("data/scores_N15.npz")
deltas, split, seeds = z["deltas"], z["split"], z["seeds"]
tr = split == "train"
D = deltas[tr]
# for plots: the 0.1 grid up to 4.0, with NaN at every Delta that is not trained, so no
# line is drawn across the held-out window
grid = deltas <= 4.0001
X = deltas[grid]
gap = np.where(tr[grid], 1.0, np.nan)
CM, CH, CP = "C0", "C1", "C2"          # model, histogram, product


def seeds_of(key):
    """(3, n_trained) array of one score for the 3 seeds."""
    return np.stack([z[f"seed{s}_{key}"][tr] for s in seeds])


def on_grid(v):
    """Values on the plot grid with NaN off the trained Delta (last axis = Delta)."""
    return v[..., grid] * gap


def band(ax, key, label, transform=lambda v: v):
    v = on_grid(transform(np.stack([z[f"seed{s}_{key}"] for s in seeds])))
    ax.plot(X, v.mean(0), "-", color=CM, label=label)
    ax.fill_between(X, v.min(0), v.max(0), color=CM, alpha=0.3)


def pts(ax, v, kind, label):
    ax.plot(X, on_grid(v), "o" if kind == CH else "s", color=kind, ms=3, label=label)


# --- KL and fidelity ---
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
band(ax[0], "KL", "transformer (3 seeds)")
pts(ax[0], z["hist_KL"], CH, "histogram")
pts(ax[0], z["prod_KL"], CP, "product")
ax[0].set_yscale("log")
ax[0].set_ylabel(r"KL(exact $\|$ model)")
band(ax[1], "F", "transformer (3 seeds)")
pts(ax[1], z["hist_F"], CH, "histogram")
pts(ax[1], z["prod_F"], CP, "product")
ax[1].set_ylim(0.9, 1.002)
ax[1].set_ylabel(r"fidelity $F=(\sum\sqrt{pq})^2$")
band(ax[2], "leak", "transformer: leak (exact sum)")
ax[2].plot(X, on_grid(z["viol"].mean(0)), "k.", ms=4, label="transformer: violating samples")
ax[2].set_yscale("symlog", linthresh=1e-5)
ax[2].set_ylabel("mass on blockade-breaking photos")
for a in ax:
    a.axvspan(0.35, 0.95, color="0.9", zorder=0)
    a.set_xlabel(r"$\Delta/\Omega$ (trained values only; shaded = held out)")
    a.legend(fontsize=8)
fig.tight_layout()
fig.savefig("figures/step5_kl_fidelity.png", dpi=120)

# --- observables ---
fig, ax = plt.subplots(1, 4, figsize=(17, 4))
band(ax[0], "M2", "transformer")
ax[0].plot(X, z["exact_M2"][grid], "k--", label="exact")
ax[0].set_ylabel(r"$\langle M^2\rangle$")
band(ax[1], "sx", "transformer", transform=lambda v: v.mean(-1))
ax[1].plot(X, z["exact_sx"][grid].mean(-1), "k--", label="exact")
pts(ax[1], z["hist_sx"].mean(-1), CH, "histogram")
pts(ax[1], z["prod_sx"].mean(-1), CP, "product")
ax[1].set_ylabel(r"$\langle\sigma^x\rangle$ per atom (from $\sqrt{q}$, never trained on)")
Eall = z["exact_E"]
band(ax[2], "E", "transformer", transform=lambda v: np.abs(v - Eall) / np.abs(Eall))
pts(ax[2], np.abs(z["hist_E"] - Eall) / np.abs(Eall), CH, "histogram")
pts(ax[2], np.abs(z["prod_E"] - Eall) / np.abs(Eall), CP, "product")
ax[2].set_yscale("log")
ax[2].set_ylabel(r"energy error $|E-E_0|/|E_0|$ (never trained on)")
for a in ax[:3]:
    a.set_xlabel(r"$\Delta/\Omega$")
    a.legend(fontsize=8)
r = np.arange(1, 15)
for d, c in zip([-0.3, 0.3, 1.0], ["C0", "C1", "C2"]):
    k = np.nonzero(np.isclose(deltas, d))[0][0]
    ax[3].plot(r, z["exact_G"][k], "k--", lw=0.8)
    ax[3].plot(r, np.mean([z[f"seed{s}_G"][k] for s in seeds], 0), "o-", color=c, ms=3, label=rf"$\Delta$={d}")
    ax[3].plot(r, z["hist_G"][k], "x", color=c, ms=4)
ax[3].set_xlabel("distance r")
ax[3].set_ylabel("G(r) (lines: model, x: histogram, dashed: exact)")
ax[3].legend(fontsize=8)
fig.tight_layout()
fig.savefig("figures/step5_observables.png", dpi=120)

# --- table ---
KL, F, Fc = seeds_of("KL"), seeds_of("F"), seeds_of("Fc")
Eex = z["exact_E"][tr]
Erel = (seeds_of("E") - Eex) / np.abs(Eex)
print(" Delta | model KL (3 seeds)       F      | hist KL   F     | prod KL   F     | model E err  | viol")
for i, d in enumerate(D):
    if i % 4 == 0 or np.isclose(d, [0.3, 1.0]).any():
        k = np.nonzero(tr)[0][i]
        print(f" {d:5.1f} | {KL[:, i].mean():.4f} ({KL[:, i].min():.4f}-{KL[:, i].max():.4f}) {F[:, i].mean():.4f} | "
              f"{z['hist_KL'][k]:.4f} {z['hist_F'][k]:.4f} | {z['prod_KL'][k]:.4f} {z['prod_F'][k]:.4f} | "
              f"{np.abs(Erel[:, i]).mean():.1e}     | {z['viol'][:, k].mean():.1e}")
print("\nSummary over the 42 trained Delta (mean over seeds):")
print(f"  model KL mean {KL.mean():.4f}, max {KL.mean(0).max():.4f} at Delta={D[KL.mean(0).argmax()]}")
print(f"  hist  KL mean {np.nanmean(z['hist_KL'][tr]):.4f};  prod KL mean {np.nanmean(z['prod_KL'][tr]):.4f}")
print(f"  model beats histogram at {np.sum(KL.mean(0) < z['hist_KL'][tr])}/42 Delta, product at {np.sum(KL.mean(0) < z['prod_KL'][tr])}/42")
print(f"  model F: min {F.mean(0).min():.4f} (at {D[F.mean(0).argmin()]}), F_C min {Fc.mean(0).min():.4f}; "
      f"F > 0.99 at {np.sum(F.mean(0) > 0.99)}/42")
print(f"  model |E err| max {np.abs(Erel).mean(0).max():.2e}; violation rate max {z['viol'][:, tr].max():.1e}, "
      f"mean {z['viol'][:, tr].mean():.1e}; leak max {seeds_of('leak').max():.1e}")
