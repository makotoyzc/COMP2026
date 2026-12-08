"""Check 3: scores are perfect on the exact p; product baseline gets <n_i> right, G wrong;
KL and fidelity of both baselines vs Delta."""
import numpy as np
import matplotlib.pyplot as plt
from chain import Chain
from scores import evaluate
import baselines as bl

ex = np.load("data/exact_N15.npz")
ph = np.load("data/photos_N15.npz")
deltas, P, split = ex["deltas"], ex["p"], ph["split"]
ch = Chain(15)


def report(name, ok, detail):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    return ok


# 1. Exact p scores perfectly at every Delta
worst = dict(KL=0.0, F=0.0, E=0.0, sx=0.0)
for k, d in enumerate(deltas):
    E, psi = ch.ground(d)
    s = evaluate(ch, P[k], P[k], d)
    worst["KL"] = max(worst["KL"], abs(s["KL"]))
    worst["F"] = max(worst["F"], abs(s["F"] - 1))
    worst["E"] = max(worst["E"], abs(s["E"] - E[0]))
    worst["sx"] = max(worst["sx"], abs(s["sx"].sum() - psi @ (ch.X @ psi)))
ok1 = report("3.1 exact p: KL=0, F=1, E=E0, sum<X_i> = <psi|X|psi>, all 54 Delta",
             all(v < 1e-9 for v in worst.values()),
             ", ".join(f"max err {k} {v:.1e}" for k, v in worst.items()))

# 2. Product baseline: its <n_i> (= photo means) match exact within sampling error;
#    its G(r) is 0 by construction while the exact G(1) is strongly negative
zmax, shift, rows = 0.0, 0.0, []
for k, d in enumerate(deltas):
    raw = ch.occ[ph["train"][k]].mean(axis=0)               # photo means
    shift = max(shift, np.max(np.abs(bl.product_marginals(ph["train"][k], ch.occ) - raw)))
    n_ex = P[k] @ ch.occ
    se = np.sqrt(n_ex * (1 - n_ex) / ph["train"].shape[1]) + 1e-12
    zmax = max(zmax, np.max(np.abs(raw - n_ex) / se))
    if np.isclose(d, [-0.5, 0.6, 3.0]).any():
        G_ex = evaluate(ch, P[k], P[k], d)["G"]
        rows.append((d, G_ex[0], G_ex[1]))
ok2 = report("3.2 photo means <n_i> = exact within sampling error", zmax < 4.5,
             f"worst |z| = {zmax:.1f} over 15 atoms x 54 Delta")
print(f"     product marginals differ from photo means only by the half count: max {shift:.1e}")
print("     exact G(r) the product model sets to 0:")
for d, g1, g2 in rows:
    print(f"     Delta={d:4.1f}: G(1) = {g1:+.4f}, G(2) = {g2:+.4f}")

# 3. Baselines' KL and fidelity vs Delta, at every Delta, each from its own photos
names = ["histogram", "product"]
res = {n: dict(KL=[], F=[], leak=[], M2=[], E=[]) for n in names}
exact = dict(M2=[], E=[], S=[])
alphas = []
for k, d in enumerate(deltas):
    tr, va = ph["train"][k], ph["val"][k]
    a = bl.best_alpha(tr, va, ch.dim)
    alphas.append(a)
    qs = dict(histogram=bl.histogram(tr, ch.dim, a),
              product=bl.product(bl.product_marginals(tr, ch.occ), ch.occ))
    for n in names:
        s = evaluate(ch, qs[n], P[k], d)
        for key in res[n]:
            res[n][key].append(s[key])
    se = evaluate(ch, P[k], P[k], d)
    exact["M2"].append(se["M2"])
    exact["E"].append(se["E"])
    exact["S"].append(ch.entropy(P[k]))
for n in names:
    for key in res[n]:
        res[n][key] = np.array(res[n][key])

print("\n Delta | S exact | hist KL  hist F | prod KL  prod F  prod leak")
for k, d in enumerate(deltas):
    if k % 5 == 0 or np.isclose(d, [0.6, 0.7]).any():
        print(f" {d:5.1f} | {exact['S'][k]:7.3f} | {res['histogram']['KL'][k]:7.4f} "
              f"{res['histogram']['F'][k]:7.4f} | {res['product']['KL'][k]:7.3f} "
              f"{res['product']['F'][k]:7.4f} {res['product']['leak'][k]:9.3f}")
print(" histogram smoothing alpha per Delta:", " ".join(f"{d:.1f}:{a:.0e}" for d, a in zip(deltas[::5], alphas[::5])))
print(f" alpha range {min(alphas):.0e} .. {max(alphas):.0e} (grid {bl.ALPHAS[0]:.0e} .. {bl.ALPHAS[-1]:.0e})")
kmax = int(np.argmax(res["product"]["KL"]))
print(f" product KL is largest at Delta = {deltas[kmax]} ({res['product']['KL'][kmax]:.3f})")

fig, ax = plt.subplots(1, 3, figsize=(14, 4))
for n, st in zip(names, ["o-", "s-"]):
    ax[0].semilogy(deltas, res[n]["KL"], st, ms=3, label=n)
    ax[1].plot(deltas, res[n]["F"], st, ms=3, label=n)
    ax[2].plot(deltas, res[n]["M2"], st, ms=3, label=n)
ax[2].plot(deltas, exact["M2"], "k-", label="exact")
for a_ in ax:
    a_.axvspan(0.35, 0.95, color="0.9", zorder=0)
    a_.set_xlabel(r"$\Delta/\Omega$")
    a_.legend()
ax[0].set_ylabel(r"KL(exact $\|$ model)")
ax[1].set_ylabel(r"fidelity $F=(\sum\sqrt{pq})^2$")
ax[2].set_ylabel(r"$\langle M^2\rangle$")
ax[0].set_title("each from its own 10,000 photos (shaded: Step 6 window)", fontsize=9)
fig.tight_layout()
fig.savefig("figures/step3_baselines.png", dpi=120)
np.savez("data/step3_baselines.npz", deltas=deltas, alphas=alphas,
         **{f"{n}_{k}": v for n in names for k, v in res[n].items()},
         **{f"exact_{k}": np.array(v) for k, v in exact.items()})
print(f"\n{sum([ok1, ok2])}/2 pass/fail checks pass (3.3 is a table)")
