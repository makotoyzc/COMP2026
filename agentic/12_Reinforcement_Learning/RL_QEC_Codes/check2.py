"""Check 2: the Knill-Laflamme score K on known codes.

Run: python check2.py   (writes figures/step2_scores.png)
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import paulis as P
import kl
from known_codes import KNOWN, FIVE_QUBIT, STEANE, SHOR, PHASE_FLIP_3, BIT_FLIP_3

rng = np.random.default_rng(1)
p = 0.05
DEP, ZONLY = 0.5, np.inf
results = []


def add(name, value, ok):
    results.append((name, value, bool(ok)))


def n_distinct_syndromes(code):
    n = code.shape[1] // 2
    E, _ = kl.errors(n, p, DEP)
    return len(set(map(bytes, kl.syndromes(code, E))))


# ---- 1. five-qubit code ------------------------------------------------------
K5 = kl.score(FIVE_QUBIT, p, DEP)
add("1. 5-qubit, depolarizing: K = 0, 16 distinct syndromes, d = 3",
    f"K = {K5:.2g}, {n_distinct_syndromes(FIVE_QUBIT)} syndromes, d = {kl.distance(FIVE_QUBIT)}",
    K5 == 0 and n_distinct_syndromes(FIVE_QUBIT) == 16 and kl.distance(FIVE_QUBIT) == 3)

# ---- 2. Steane and Shor (Shor is degenerate) ---------------------------------
for name, code in (("Steane", STEANE), ("Shor", SHOR)):
    n = code.shape[1] // 2
    K, d, ns = kl.score(code, p, DEP), kl.distance(code), n_distinct_syndromes(code)
    naive = ns == 1 + 3 * n                       # "all syndromes different?"
    add(f"2. {name}: K = 0, d = 3 ({ns} of {1 + 3 * n} syndromes distinct; "
        f"naive all-distinct test says {'pass' if naive else 'fail'})",
        f"K = {K:.2g}, d = {d}", K == 0 and d == 3)
add("2. Shor: naive all-distinct test fails, but K = 0 (Z1Z2 is a stabilizer)", "",
    n_distinct_syndromes(SHOR) < 28 and kl.score(SHOR, p, DEP) == 0)

# ---- 3. repetition codes -----------------------------------------------------
Kz, Kd = kl.score(PHASE_FLIP_3, p, ZONLY), kl.score(PHASE_FLIP_3, p, DEP)
add("3. phase flip: K = 0 for Z-only, K > 0 depolarizing, d = 1",
    f"{Kz:.2g}, {Kd:.4f}, d = {kl.distance(PHASE_FLIP_3)}",
    Kz == 0 and Kd > 0 and kl.distance(PHASE_FLIP_3) == 1)
Kbz, Kbd = kl.score(BIT_FLIP_3, p, ZONLY), kl.score(BIT_FLIP_3, p, DEP)
Kbx = kl.score(BIT_FLIP_3, p, 0.0)                # eta = 0: X and Y only
add("3. bit flip: K > 0 for Z-only, depolarizing, and eta = 0 (Y1 looks like X1), d = 1",
    f"{Kbz:.4f}, {Kbd:.4f}, {Kbx:.4f}, d = {kl.distance(BIT_FLIP_3)}",
    Kbz > 0 and Kbd > 0 and Kbx > 0 and kl.distance(BIT_FLIP_3) == 1)

# ---- 4. "do nothing" start vs hand count -------------------------------------
# n = 2, S = <Z2>.  Bad: (I,X1) (I,Y1) (I,Z1);  X1Y1, X1Z1, Y1Z1;  (X1|Y1|Z1) x Z2.
for eta in (DEP, 10.0, ZONLY):
    px, py, pz = kl.pauli_probs(p, eta)
    hand = (px + py + pz) + (px * py + px * pz + py * pz) + pz * (px + py + pz)
    K = kl.score(P.start_code(2), p, eta)
    add(f"4. n = 2 start, eta = {eta}: K = hand count", f"{K:.6f} vs {hand:.6f}",
        np.isclose(K, hand))
w = p / 3
K5start = kl.score(P.start_code(5), p, DEP)
add("4. n = 5 start, depolarizing: K = 3w + 15w^2 (w = p/3)",
    f"{K5start:.6f} vs {3 * w + 15 * w ** 2:.6f}", np.isclose(K5start, 3 * w + 15 * w ** 2))


# ---- 5. relabeling qubits never changes K ------------------------------------
def random_code(n, length=40):
    M = P.start_code(n)
    gates = P.actions(n)
    for g in rng.integers(len(gates), size=length):
        M = P.apply_gate(M, gates[g])
    return M


codes = np.array([random_code(5) for _ in range(500)])
perm = rng.permutation(5)
relabeled = codes[..., np.concatenate([perm, 5 + perm])]
diff = np.abs(kl.score(codes, p, 3.0) - kl.score(relabeled, p, 3.0)).max()
add("5. relabeling qubits leaves K unchanged (500 random 5-qubit codes, eta = 3)",
    f"max diff {diff:.1g} (float rounding)", diff < 1e-12)

# ---- 6. same bad set as Olle et al.: K = 0  <=>  distance >= 3 -----------------
# Their error set is every Pauli of weight < d; pair products of weight <= 1 errors
# are exactly the Paulis of weight <= 2, so the two tests must agree.
codes = np.concatenate([codes, FIVE_QUBIT[None]])
K = kl.score(codes, p, DEP)
d = np.array([kl.distance(c) for c in codes])
mismatch = int(((K == 0) != (d >= 3)).sum())
add(f"6. K = 0 ⇔ d ≥ 3, 501 codes ({int((d >= 3).sum())} with d = 3)",
    f"{mismatch} mismatches", mismatch == 0)

# ---- report ------------------------------------------------------------------
print("| Check | Result | Pass |\n|---|---|---|")
for name, val, ok in results:
    print(f"| {name} | {val} | {'yes' if ok else 'NO'} |")
print("\nCheck 2:", "PASS" if all(r[2] for r in results) else "FAIL")

# ---- plot: K vs eta ----------------------------------------------------------
etas = np.logspace(np.log10(0.5), 4, 200)
fig, ax = plt.subplots(figsize=(6, 4))
curves = {"5-qubit start (do nothing)": P.start_code(5),
          "3-qubit phase flip": PHASE_FLIP_3, "3-qubit bit flip": BIT_FLIP_3}
for name, code in curves.items():
    ax.plot(etas, [kl.score(code, p, e) for e in etas], label=name)
Kperfect = [max(kl.score(c, p, e) for c in (FIVE_QUBIT, STEANE, SHOR)) for e in etas]
ax.plot(etas, Kperfect, label="5-qubit, Steane, Shor (all K = 0)")
ax.set_xscale("log")
ax.set_xlabel("noise bias η = p_Z / (p_X + p_Y)")
ax.set_ylabel(f"score K  (p = {p})")
ax.set_title("K = 0: every likely error can be fixed")
ax.legend(loc="center right", bbox_to_anchor=(1, 0.67))
fig.tight_layout()
fig.savefig("figures/step2_scores.png", dpi=150)
print("wrote figures/step2_scores.png")
