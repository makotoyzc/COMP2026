"""Check 8: entanglement of the model's state psi = sqrt(q), against the exact ground state.

The model was trained on photos only (one basis, no phases). Because the exact ground
state has all amplitudes >= 0, sqrt(q) is a full quantum state, so its entanglement
entropy is a prediction the training never saw.

1. The cut-by-cut Schmidt code (entangle.py) equals a plain SVD of the full 2^15 vector.
2. Half-chain S_vN vs Delta, model (3 seeds) vs exact, N = 15 on a fine grid and N = 25
   at the photo Delta values; held-out window shaded.
3. The profile S(cut) at a held-out Delta, N = 25.
"""
import time
import numpy as np
import matplotlib.pyplot as plt
from chain import Chain
from model import load_model
from entangle import S_vN, profile

SEEDS, EPOCHS = [0, 1, 2], 40
t0 = time.time()

# 1. against a full-space SVD
ch = Chain(15)
_, psi = ch.ground(0.6)
full = np.zeros(2 ** 15)
full[ch.states] = psi
err = 0.0
for c in range(1, 15):
    lam = np.linalg.svd(full.reshape(2 ** (15 - c), 2 ** c), compute_uv=False) ** 2
    lam = lam[lam > 1e-300]
    err = max(err, abs(S_vN(ch, psi, c) + np.sum(lam * np.log(lam))))
print(f"[{'PASS' if err < 1e-10 else 'FAIL'}] 8.1 Schmidt code vs full SVD, all 14 cuts: max diff {err:.1e}")

# 2. half-chain entropy vs Delta
out = {}
for N, grid in [(15, np.round(np.arange(-1.0, 4.0001, 0.05), 4)),
                (25, np.load("data/photos_N25.npz")["deltas"])]:
    ch = Chain(N)
    half = N // 2                                  # cut after atom N//2 - 1 (7 | 8 atoms for N = 15)
    models = [load_model(f"data/ckpt/N{N}_s{s}_ep{EPOCHS}.pt", device="mps") for s in SEEDS]
    ex = np.zeros(len(grid))
    mo = np.zeros((len(SEEDS), len(grid)))
    for i, d in enumerate(grid):
        _, psi = ch.ground(d)
        ex[i] = S_vN(ch, psi, half)
        for j, m in enumerate(models):
            q = np.exp(m.logq(ch.occ, d))
            mo[j, i] = S_vN(ch, np.sqrt(q / q.sum()), half)
    out[N] = (grid, ex, mo)
    w = (grid >= 0.35) & (grid <= 0.95)
    rel = np.abs(mo.mean(0) - ex) / ex.max()
    print(f"N = {N}: exact S_half peaks at {ex.max():.4f} (Delta {grid[ex.argmax()]}), model at "
          f"{mo.mean(0).max():.4f} (Delta {grid[mo.mean(0).argmax()]}); worst |model - exact| / peak: "
          f"{rel[~w & (grid <= 4)].max():.3f} at trained Delta, {rel[w].max():.3f} in the window "
          f"({time.time() - t0:.0f} s)")

# 3. profile at a held-out Delta, N = 25
ch = Chain(25)
d = 0.5
_, psi = ch.ground(d)
prof_ex = profile(ch, psi ** 2)
prof_m = np.array([profile(ch, np.exp(load_model(f"data/ckpt/N25_s{s}_ep{EPOCHS}.pt", device="mps").logq(ch.occ, d)))
                   for s in SEEDS])
print(f"N = 25, Delta = {d} (no photos): profile max |model - exact| = "
      f"{np.abs(prof_m.mean(0) - prof_ex).max():.4f} (peak {prof_ex.max():.4f})")
np.savez("data/step8_entanglement.npz", **{f"N{N}_{k}": v for N, t in out.items()
                                           for k, v in zip(["grid", "exact", "model"], t)},
         prof_delta=d, prof_exact=prof_ex, prof_model=prof_m)

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
for a, N in zip(ax[:2], [15, 25]):
    grid, ex, mo = out[N]
    a.plot(grid, ex, "k--", label="exact ground state")
    a.plot(grid, mo.mean(0), "-" if N == 15 else "o-", ms=3, color="C0", label="transformer, ψ = √q (3 seeds)")
    a.fill_between(grid, mo.min(0), mo.max(0), color="C0", alpha=0.3)
    a.axvspan(0.35, 0.95, color="0.85", zorder=0, label="no photos")
    a.set_xlabel(r"$\Delta/\Omega$")
    a.set_ylabel(f"half-chain entanglement entropy, N = {N}")
    a.set_xlim(-1, 4)
ax[0].legend(fontsize=8)
cuts = np.arange(1, 25)
ax[2].plot(cuts, prof_ex, "k--", label="exact")
ax[2].plot(cuts, prof_m.mean(0), "o", ms=4, color="C0", label="transformer (3 seeds)")
ax[2].set_xlabel("cut position (atoms on the left)")
ax[2].set_ylabel(f"entanglement entropy, N = 25, Δ = {d} (no photos)")
ax[2].legend(fontsize=8)
fig.tight_layout()
fig.savefig("figures/step8_entanglement.png", dpi=120)
print(f"done, {time.time() - t0:.0f} s")
