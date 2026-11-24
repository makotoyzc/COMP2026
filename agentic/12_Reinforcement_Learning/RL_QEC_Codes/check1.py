"""Check 1: bit rules vs dense matrices, commutation, canonical form, group.

Run: python check1.py   (writes figures/step1_codes.png)
"""
import itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, to_rgb

import paulis as P
from known_codes import KNOWN

rng = np.random.default_rng(0)

# ---- dense matrices (qubit 0 is the leftmost tensor factor) ------------------
I2 = np.eye(2)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.diag([1, -1]).astype(complex)
Y = 1j * X @ Z
SINGLE = {(0, 0): I2, (1, 0): X, (0, 1): Z, (1, 1): Y}


def kron_all(ms):
    out = np.array([[1.0 + 0j]])
    for m in ms:
        out = np.kron(out, m)
    return out


def dense_pauli(p):
    n = len(p) // 2
    return kron_all([SINGLE[(int(p[i]), int(p[n + i]))] for i in range(n)])


def dense_gate(gate, n):
    Hd = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    Sd = np.diag([1, 1j])
    if gate[0] in ("H", "S"):
        one = Hd if gate[0] == "H" else Sd
        return kron_all([one if q == gate[1] else I2 for q in range(n)])
    c, t = gate[1], gate[2]
    P0, P1 = np.diag([1, 0]), np.diag([0, 1])
    return (kron_all([P0 if q == c else I2 for q in range(n)])
            + kron_all([P1 if q == c else X if q == t else I2 for q in range(n)]))


def same_up_to_phase(A, B):
    return np.isclose(abs(np.trace(A.conj().T @ B)), A.shape[0])


def all_paulis(n):
    return np.array([list(b) for b in itertools.product([0, 1], repeat=2 * n)], dtype=np.uint8)


def random_code(n, length=40):
    M = P.start_code(n)
    gates = P.actions(n)
    for g in rng.integers(len(gates), size=length):
        M = P.apply_gate(M, gates[g])
    return M


results = []

# ---- 1. gate rules vs matrices, n = 3 ----------------------------------------
n = 3
paulis3 = all_paulis(n)
bad = 0
for gate in P.actions(n):
    U = dense_gate(gate, n)
    predicted = P.apply_gate(paulis3, gate)
    for p, q in zip(paulis3, predicted):
        if not same_up_to_phase(U @ dense_pauli(p) @ U.conj().T, dense_pauli(q)):
            bad += 1
results.append(("1. U P U† = bit rule, 12 gates × 64 strings (n = 3)",
                f"{12 * 64 - bad} / {12 * 64}", bad == 0))

# ---- 2. commutation, n = 4 ---------------------------------------------------
n = 4
A = rng.integers(2, size=(1000, 2 * n)).astype(np.uint8)
B = rng.integers(2, size=(1000, 2 * n)).astype(np.uint8)
agree = 0
for a, b in zip(A, B):
    Pa, Pb = dense_pauli(a), dense_pauli(b)
    commutes = np.allclose(Pa @ Pb, Pb @ Pa)
    agree += commutes == (P.symp(a, b) == 0)
n_comm = int((P.symp(A, B) == 0).sum())
results.append((f"2. symp = 0 ⇔ PQ = QP, 1000 random pairs (n = 4; {n_comm} commute)",
                f"{agree} / 1000", agree == 1000))

# ---- 3. canonical form -------------------------------------------------------
changed = 0
for _ in range(1000):
    n = int(rng.integers(3, 6))
    M = random_code(n)
    M2 = M.copy()
    for _ in range(10):                          # random row operations
        i, j = rng.choice(n - 1, size=2, replace=False)
        if rng.random() < 0.5:
            M2[i] ^= M2[j]                       # multiply generator j into i
        else:
            M2[[i, j]] = M2[[j, i]]              # swap
    changed += P.key(M) != P.key(M2)
results.append(("3a. row operations leave the key unchanged (1000 codes, n = 3-5)",
                f"{1000 - changed} / 1000", changed == 0))

for n in (3, 4):
    codes = [random_code(n) for _ in range(1000)]
    keys = P.key(np.array(codes))
    sets = [frozenset(map(bytes, P.group(M))) for M in codes]
    mismatch, same = 0, 0
    for i in range(1000):
        for j in range(i + 1, 1000):
            eq_key, eq_set = keys[i] == keys[j], sets[i] == sets[j]
            mismatch += eq_key != eq_set
            same += eq_set
    results.append((f"3b. key equal ⇔ group equal, 1000 codes n = {n} "
                    f"({same} equal pairs, {len(set(keys))} distinct codes)",
                    f"{mismatch} mismatches", mismatch == 0))

# batched canonical = one-at-a-time canonical
batch = np.array([random_code(5) for _ in range(200)])
one_by_one = np.array([P.canonical(M) for M in batch])
results.append(("3c. batched canonical form = one at a time (200 codes, n = 5)", "",
                bool((P.canonical(batch) == one_by_one).all())))

# ---- 4. group size and commutation -------------------------------------------
ok4, tested = True, 0
codes4 = list(KNOWN.values()) + [random_code(int(rng.integers(3, 8))) for _ in range(200)]
for M in codes4:
    G = P.group(M)
    n = M.shape[1] // 2
    distinct = len(set(map(bytes, G)))
    ok4 &= distinct == 2 ** (n - 1) and (P.symp_matrix(G, G) == 0).all()
    tested += 1
results.append((f"4. 2^(n-1) distinct elements, all commuting ({tested} codes)", "", bool(ok4)))

# ---- report ------------------------------------------------------------------
print("| Check | Result | Pass |\n|---|---|---|")
for name, val, ok in results:
    print(f"| {name} | {val} | {'yes' if ok else 'NO'} |")
print("\nCheck 1:", "PASS" if all(r[2] for r in results) else "FAIL")

# ---- plot: the known codes as grids ------------------------------------------
show = ["3-qubit phase flip", "5-qubit", "Steane", "Shor"]
cmap = ListedColormap([(1, 1, 1), to_rgb("C0"), to_rgb("C1"), to_rgb("C2")])  # I X Y Z
fig, axes = plt.subplots(1, 4, figsize=(13, 3.6),
                         gridspec_kw={"width_ratios": [KNOWN[s].shape[1] // 2 for s in show]})
for ax, name in zip(axes, show):
    M = KNOWN[name]
    n = M.shape[1] // 2
    idx = M[:, :n] + 2 * M[:, n:]                 # 0 I, 1 X, 2 Z, 3 Y
    idx = np.choose(idx, [0, 1, 3, 2])            # -> 0 I, 1 X, 2 Y, 3 Z
    ax.imshow(idx, cmap=cmap, vmin=0, vmax=3)
    for (r, c), v in np.ndenumerate(idx):
        if v:
            ax.text(c, r, "IXYZ"[v], ha="center", va="center", color="w", fontweight="bold")
    ax.set_xticks(range(n), [str(q + 1) for q in range(n)])
    ax.set_yticks(range(len(M)), [f"g{r + 1}" for r in range(len(M))])
    ax.set_xticks(np.arange(-0.5, n), minor=True)
    ax.set_yticks(np.arange(-0.5, len(M)), minor=True)
    ax.grid(which="minor", color="0.8")
    ax.tick_params(which="minor", length=0)
    ax.set_xlabel("qubit")
    ax.set_title(f"{name.replace('3-qubit ', '')}\n[[{n},1]], {len(M)} gen.")
fig.tight_layout()
fig.savefig("figures/step1_codes.png", dpi=150)
print("wrote figures/step1_codes.png")
