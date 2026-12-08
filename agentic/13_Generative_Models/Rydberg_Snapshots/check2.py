"""Check 2: KL(histogram || exact) vs number of photos M.

Two references:
- exact expected KL: each string's count is Binomial(M, p_x), so
  E[KL] = sum_x E[h log h] - sum_x p_x log p_x, summed exactly over the binomial;
- the large-M rule (strings seen - 1) / 2M, valid only when every string has M p_x >> 1.
"""
import numpy as np
from scipy.stats import binom
import matplotlib.pyplot as plt
from chain import Chain

ex = np.load("data/exact_N15.npz")
ph = np.load("data/photos_N15.npz")
deltas, P = ex["deltas"], ex["p"]
ch = Chain(15)
rng = np.random.default_rng(2)
Ms = np.array([100, 300, 1000, 3000, 10_000, 30_000, 100_000])
REPEAT = 20
show = [-0.5, 0.6, 3.0]



def expected_kl(p, M):
    """Exact E[KL(h || p)] for h = Binomial(M, p) / M per string."""
    total = 0.0
    for px in p[p > 0]:
        mu, sd = M * px, np.sqrt(M * px * (1 - px))
        n = np.arange(max(1, int(mu - 12 * sd) - 5), min(M, int(mu + 12 * sd) + 5) + 1)
        h = n / M
        total += np.sum(binom.pmf(n, M, px) * h * np.log(h))
    return total - np.sum(p[p > 0] * np.log(p[p > 0]))


fig, ax = plt.subplots(figsize=(6, 4.5))
ok = True
worst_z = 0.0
print("Delta |      M | KL(hist||p) +- err | exact E[KL] | (seen-1)/2M")
for d in show:
    p = P[np.isclose(deltas, d)][0]
    kl, pred, exact = [], [], []
    for M in Ms:
        kls, preds = [], []
        for _ in range(REPEAT):
            h = np.bincount(rng.choice(ch.dim, size=M, p=p), minlength=ch.dim) / M
            m = h > 0
            kls.append(np.sum(h[m] * np.log(h[m] / p[m])))
            preds.append((m.sum() - 1) / (2 * M))
        kl.append(np.mean(kls))
        err = np.std(kls) / np.sqrt(REPEAT)
        pred.append(np.mean(preds))
        exact.append(expected_kl(p, M))
        z = (kl[-1] - exact[-1]) / err
        worst_z = max(worst_z, abs(z))
        print(f"{d:5.1f} | {M:6d} | {kl[-1]:9.5f} +- {err:.5f} | {exact[-1]:11.5f} | {pred[-1]:11.5f}   z={z:+.1f}")
    ok &= np.all(np.diff(kl) < 0)
    line, = ax.loglog(Ms, kl, "o", label=rf"$\Delta$={d}: sampled")
    ax.loglog(Ms, exact, "-", color=line.get_color(), label="exact expectation")
    ax.loglog(Ms, pred, ":", color=line.get_color(), label=r"(seen$-$1)/2M")
ax.set_xlabel("number of photos M")
ax.set_ylabel(r"KL(histogram $\|$ exact)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("figures/step2_kl_vs_photos.png", dpi=120)
ok &= worst_z < 3.5
print(f"[{'PASS' if ok else 'FAIL'}] KL falls monotonically and matches the exact expectation (worst |z| = {worst_z:.1f}, need < 3.5)")

# Photos drawn as rows of dots (filled = excited atom), from the saved training photos
fig, ax = plt.subplots(1, 3, figsize=(10, 4))
occ = ch.occ
for a, d in zip(ax, show):
    k = np.nonzero(np.isclose(ph["deltas"], d))[0][0]
    rows = occ[ph["train"][k, :20]]
    yy, xx = np.nonzero(rows)
    a.scatter(np.tile(np.arange(15), 20), np.repeat(np.arange(20), 15), s=18,
              facecolors="none", edgecolors="0.6")
    a.scatter(xx, yy, s=18, color="k")
    a.set_title(rf"$\Delta/\Omega$ = {d}")
    a.set_xlabel("atom")
    a.invert_yaxis()
    a.set_yticks([])
ax[0].set_ylabel("photo")
fig.tight_layout()
fig.savefig("figures/step2_photos.png", dpi=120)
