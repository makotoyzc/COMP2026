"""Check 3: the answer key. Every code for n = 3, 4, 5 (needs data/codes_n{n}.npz).

Run: python check3.py   (writes figures/step3_answer_key.png)
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import paulis as P
import kl

p = 0.05
rng = np.random.default_rng(3)
ETAS = np.logspace(np.log10(0.5), 4, 61)
results = []


def add(name, value, ok):
    results.append((name, value, bool(ok)))


def load(n):
    d = np.load(f"data/codes_n{n}.npz")
    bad = np.unpackbits(d["bad"], axis=1, count=int(d["n_pairs"])).astype(bool)
    return {k: d[k] for k in ("codes", "keys", "parent", "gate", "level")} | {"bad": bad}


def scores(bad, n, eta):
    _, w = kl.error_pairs(n, p, eta)
    return bad.astype(np.float32) @ w.astype(np.float32)


def is_min(K, Kmin):
    return K <= Kmin + 1e-6 * max(Kmin, 1e-12)   # float32 rounding between equal sums


def circuit(D, i):
    """Shortest gate list that builds code i from the start code."""
    gates = []
    while D["parent"][i] >= 0:
        gates.append(int(D["gate"][i]))
        i = int(D["parent"][i])
    return gates[::-1]


def count_formula(n):
    num = np.prod([2 ** (2 * (n - i)) - 1 for i in range(n - 1)], dtype=object)
    den = np.prod([2 ** (i + 1) - 1 for i in range(n - 1)], dtype=object)
    return num // den


data, Kstar = {}, {}
for n in (3, 4, 5):
    D = data[n] = load(n)
    N = len(D["codes"])
    # 1. count
    add(f"1. n = {n}: codes found = count formula", f"{N:,} vs {count_formula(n):,}",
        N == count_formula(n) and len(np.unique(D["keys"])) == N)
    # K at depolarizing and on the eta grid
    D["K_dep"] = scores(D["bad"], n, 0.5)
    D["K_z"] = scores(D["bad"], n, np.inf)
    Kstar[n] = np.array([scores(D["bad"], n, e).min() for e in ETAS])
    # 4. round trip
    gates = P.actions(n)
    ok = 0
    for i in rng.choice(N, size=100, replace=False):
        M = P.start_code(n)
        for g in circuit(D, i):
            M = P.apply_gate(M, gates[g])
        ok += P.key(M) == D["keys"][i]
    add(f"4. n = {n}: replaying the stored shortest circuit rebuilds the code", f"{ok} / 100",
        ok == 100)

# 2. depolarizing: no perfect code at n = 3, 4; at n = 5 only 5-qubit-like codes
for n in (3, 4):
    add(f"2. n = {n}, depolarizing: no code with K = 0",
        f"{int((data[n]['K_dep'] == 0).sum())} perfect, best K = {data[n]['K_dep'].min():.5f}",
        (data[n]["K_dep"] == 0).sum() == 0)
D5 = data[5]
perfect = np.nonzero(D5["K_dep"] == 0)[0]
codes_p = D5["codes"][perfect]
allp = ((np.arange(4 ** 5)[:, None] >> np.arange(10)) & 1).astype(np.uint8)
wt = (allp[:, :5] | allp[:, 5:]).sum(1)
dist = np.concatenate([[wt[row].min() for row in kl.bad_pairs(codes_p[s:s + 500], allp)]
                       for s in range(0, len(codes_p), 500)])
G = P.group(codes_p)                                         # (#perfect, 16, 10)
gw = (G[..., :5] | G[..., 5:]).sum(-1)
weights_ok = ((np.sort(gw, axis=1) == [0] + [4] * 15).all(1))
add("2. n = 5, depolarizing: perfect codes exist; all have d = 3 and weights 1 + 15 × wt 4",
    f"{len(perfect):,} perfect ({len(perfect) / len(D5['codes']):.3%}); d = 3: "
    f"{int((dist == 3).sum())}; weights: {int(weights_ok.sum())}",
    len(perfect) > 0 and (dist == 3).all() and weights_ok.all())

# 2b. are the perfect codes all one code, up to relabeling qubits and local gates?
# A one-qubit Clifford (mod Paulis) is one of the 6 invertible 2x2 bit matrices on (x_i, z_i).
import itertools
from known_codes import FIVE_QUBIT
LOCAL = [np.array(m, dtype=np.uint8).reshape(2, 2) for m in itertools.product([0, 1], repeat=4)
         if (m[0] * m[3] + m[1] * m[2]) % 2 == 1]
orbit = []
for perm in itertools.permutations(range(5)):
    M = FIVE_QUBIT[:, list(perm) + [5 + q for q in perm]]
    pairs = np.stack([M[:, :5], M[:, 5:]], -1)                # (4, 5 qubits, 2)
    imgs = np.stack([[pairs[:, q] @ A.T % 2 for A in LOCAL] for q in range(5)])  # (5, 6, 4, 2)
    for choice in itertools.product(range(6), repeat=5):
        out = np.stack([imgs[q, c] for q, c in enumerate(choice)], 1)          # (4, 5, 2)
        orbit.append(np.concatenate([out[..., 0], out[..., 1]], 1))
orbit_keys = np.unique(P.key(np.array(orbit)))
same = np.array_equal(np.sort(D5["keys"][perfect]), orbit_keys)
add("2b. the perfect 5-qubit codes = the 5-qubit code's orbit (120 relabelings × 6^5 local gates)",
    f"orbit {len(orbit_keys):,} codes, equal set: {same}", same)

# 3. Z-only noise at n = 3
nz = int((data[3]["K_z"] == 0).sum())
add("3. n = 3, Z-only noise: codes with K = 0 exist", f"{nz} of 315", nz > 0)

print("| Check | Result | Pass |\n|---|---|---|")
for name, val, ok in results:
    print(f"| {name} | {val} | {'yes' if ok else 'NO'} |")
print("\nCheck 3:", "PASS" if all(r[2] for r in results) else "FAIL")

# ---- numbers for the update --------------------------------------------------
print("\n## numbers")
for n in (3, 4, 5):
    lv = data[n]["level"]
    print(f"n = {n}: levels 0..{lv.max()}, mean encoder length {lv.mean():.2f}; "
          f"farthest code: {[P.to_str(r) for r in data[n]['codes'][lv == lv.max()][0]]}")
lv_p = D5["level"][perfect]
print("perfect 5-qubit codes by encoder length:",
      dict(zip(*np.unique(lv_p, return_counts=True))))
i0 = perfect[np.argmin(lv_p)]
gates5 = P.actions(5)
print("a shortest perfect encoder:", [gates5[g] for g in circuit(D5, i0)],
      "->", [P.to_str(r) for r in D5["codes"][i0]])
for n in (3, 4):
    print(f"n = {n}, Z-only: {(data[n]['K_z'] == 0).sum()} perfect, "
          f"shortest encoder {data[n]['level'][data[n]['K_z'] == 0].min()} gates")

# best code class vs eta at n = 3, 4. A class = how many bad pairs of each type
# (I,x) (I,z) (x,x) (x,z) (z,z); it fixes K(eta) completely.
# eta now goes down to 1e-3 (X/Y-heavy noise): above 0.5 nothing changes (Step 3 update).
SCAN = np.logspace(-3, 4, 141)
switch = {}
for n, pp in ((3, 0.05), (4, 0.01), (4, 0.05), (4, 0.1)):
    D = data[n]
    sig = kl.code_class(D["bad"], n)
    print(f"\nn = {n}, p = {pp}: best class vs eta  [bad pairs (I,x) (I,z) (x,x) (x,z) (z,z)]")
    prev = None
    for e in SCAN:
        _, w = kl.error_pairs(n, pp, e)
        K = D["bad"].astype(np.float32) @ w.astype(np.float32)
        best = np.unique(sig[is_min(K, K.min())], axis=0)
        cur = [tuple(int(v) for v in b) for b in best]
        if cur != prev:
            cnt = [int((sig == b).all(1).sum()) for b in best]
            ex = np.nonzero((sig == best[0]).all(1))[0][0]
            print(f"  from eta = {e:9.3g}: classes {cur}, {cnt} codes, K* = {K.min():.5f}, "
                  f"e.g. {[P.to_str(r) for r in D['codes'][ex]]}")
            if prev is not None and len(cur) == 1:
                switch.setdefault((n, pp), e)
            prev = cur

print("\nfirst eta where a single new best class takes over:", switch)

# ---- plot --------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
ax = axes[0]
bins = np.linspace(0, max(data[n]["K_dep"].max() for n in data) * 1.02, 60)
for i, n in enumerate((3, 4, 5)):
    K = data[n]["K_dep"]
    pos = K[K > 0]
    ax.hist(pos, bins=bins, weights=np.full(len(pos), 1 / len(K)), histtype="step", lw=1.5,
            color=f"C{i}", label=f"n = {n} ({len(K):,} codes)")
    if (K == 0).any():
        ax.plot(0, (K == 0).mean(), "*", ms=12, color=f"C{i}",
                label=f"n = {n}, exactly K = 0: {(K == 0).mean():.2%}")
ax.set_yscale("log")
ax.set_xlabel(f"K, depolarizing, p = {p}")
ax.set_ylabel("fraction of codes")
ax.set_title("(a) score of every code")
ax.legend(fontsize=8)

ax = axes[1]
for n in (3, 4, 5):
    lv = data[n]["level"]
    ax.plot(np.arange(lv.max() + 1), np.bincount(lv) / len(lv), "o-", label=f"n = {n}, all")
ax.plot(np.arange(lv.max() + 1), np.bincount(lv_p, minlength=lv.max() + 1) / len(lv_p),
        "s--", label="n = 5, perfect only")
ax.set_xlabel("shortest encoder length (gates)")
ax.set_ylabel("fraction of codes")
ax.set_title("(b) how far each code is from the start")
ax.legend()

ax = axes[2]
for i, n in enumerate((3, 4)):
    ax.plot(SCAN, [scores(data[n]["bad"], n, e).min() for e in SCAN], color=f"C{i}",
            label=f"n = {n}")
ax.plot([], [], color="C2", label="n = 5: K* = 0 at every η")
ax.set_xscale("log")
ax.set_yscale("log")
for (n, pp), e in switch.items():
    if pp == p:
        e = 0.5 if n == 3 else e          # n = 3: exact tie at eta = 0.5, then the switch
        ax.axvline(e, color="0.5", ls=":", lw=1)
        left = n == 4
        ax.annotate(f"n = {n}: best\ncode changes", (e, 0.03), xytext=(-4 if left else 4, 0),
                    textcoords="offset points", fontsize=8, va="top",
                    ha="right" if left else "left")
ax.set_xlabel("noise bias η = p_Z / (p_X + p_Y)")
ax.set_ylabel("best possible K*(η)")
ax.set_title("(c) the best code at each noise bias")
ax.legend(loc="lower left", fontsize=8)
fig.tight_layout()
fig.savefig("figures/step3_answer_key.png", dpi=150)
print("\nwrote figures/step3_answer_key.png")
