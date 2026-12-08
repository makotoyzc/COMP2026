"""Check 1: exact solver. Counts, full-space comparison, limits, signs, phase diagram."""
import time
import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt
from chain import Chain, basis

t0 = time.time()
results = []


def record(name, ok, detail):
    results.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


# 1. Basis size = Fibonacci F(N+2)
fib = [0, 1]
while len(fib) < 30:
    fib.append(fib[-1] + fib[-2])
sizes = {N: len(basis(N)) for N in range(5, 26)}
ok = all(sizes[N] == fib[N + 2] for N in sizes)
record("1 basis = F(N+2), N=5..25", ok, f"N=15 -> {sizes[15]}, N=25 -> {sizes[25]}")

# 2. Full 2^10 space with a neighbor repulsion V: E0 -> constrained E0 as V grows
N, delta = 10, 1.0
E_hard = Chain(N).ground(delta)[0][0]
full = np.arange(2 ** N)
occ = ((full[:, None] >> np.arange(N)) & 1).astype(float)
r = np.concatenate([full for i in range(N)])
c = np.concatenate([full ^ (1 << i) for i in range(N)])
X = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(2 ** N, 2 ** N))
nn = (occ[:, :-1] * occ[:, 1:]).sum(axis=1)
gaps = []
for V in [10, 100, 1000, 10000]:
    H = -0.5 * X - delta * sp.diags(occ.sum(axis=1)) + V * sp.diags(nn)
    E_V = np.linalg.eigvalsh(H.toarray())[0]
    gaps.append((V, E_V - E_hard))
shrinks = all(abs(gaps[k + 1][1]) < abs(gaps[k][1]) / 5 for k in range(len(gaps) - 1))
record("2 full space, E0(V) -> E0(blockade)", shrinks and abs(gaps[-1][1]) < 1e-3,
       ", ".join(f"V={V}: {d:+.2e}" for V, d in gaps))

# 3. Limits (N = 15)
c15 = Chain(15)
neel = int("".join("1" if i % 2 == 0 else "0" for i in range(15))[::-1], 2)
i_neel = np.searchsorted(c15.states, neel)
p_lo, p_hi = c15.p(-20.0), c15.p(+20.0)
p_om0 = c15.p(1.0, omega=0.0)
record("3a Delta=-20: p(all 0) > 0.99", p_lo[0] > 0.99, f"p = {p_lo[0]:.5f}")
record("3b Delta=+20: p(1010...1) > 0.99", p_hi[i_neel] > 0.99, f"p = {p_hi[i_neel]:.5f}")
record("3c Omega=0: one string", np.isclose(p_om0.max(), 1.0) and p_om0.argmax() == i_neel,
       f"max p = {p_om0.max():.6f} at the 1010...1 string")

# 4. All amplitudes >= 0 after fixing the overall sign
worst = 0.0
for N in [15, 23]:
    ch = Chain(N)
    for d in np.linspace(-1, 4, 11):
        worst = min(worst, ch.ground(d)[1].min())
record("4 all amplitudes >= 0 (N=15, 23; 11 Delta each)", worst > -1e-10, f"min psi = {worst:.1e}")

# 5. Phase diagram for N = 11, 15, 19, 23
Ns = [11, 15, 19, 23]
deltas = np.round(np.arange(-1.0, 4.0001, 0.02), 4)
data = {}
for N in Ns:
    ch = Chain(N)
    i, j = N // 4, N // 4 + N // 2       # two sites half a chain apart, around the center
    rows = []
    psi_prev = None
    for d in deltas:
        E, psi = ch.ground(d, k=2)
        p = psi ** 2
        ov = abs(psi_prev @ psi) if psi_prev is not None else np.nan
        rows.append([E[1] - E[0], ch.M2(p), ch.binder(p), ch.entropy(p), ch.G(p, i, j), ov])
        psi_prev = psi
    data[N] = np.array(rows)
    print(f"  N={N} done ({time.time() - t0:.0f} s)")

h = deltas[1] - deltas[0]
mid = (deltas[1:] + deltas[:-1]) / 2


def chi_F(N):
    """Fidelity susceptibility per site, on the midpoints between grid values."""
    ov = data[N][1:, 5]
    return 2 * (1 - ov) / h ** 2 / N


def crossing(y1, y2, x, lo, hi):
    """Delta where y1 - y2 changes sign, inside [lo, hi] (linear interpolation)."""
    d = y1 - y2
    m = (x >= lo) & (x <= hi)
    xs, ds = x[m], d[m]
    k = np.nonzero(np.sign(ds[:-1]) != np.sign(ds[1:]))[0]
    if len(k) == 0:
        return np.nan
    k = k[0]
    return xs[k] - ds[k] * (xs[k + 1] - xs[k]) / (ds[k + 1] - ds[k])


print("\nTransition estimates (Delta_c / Omega):")
print(" pair    | N*gap cross | N^(1/4) M^2 cross | Binder cross")
est = []
for a, b in zip(Ns[:-1], Ns[1:]):
    g = crossing(a * data[a][:, 0], b * data[b][:, 0], deltas, 0.0, 2.0)
    m = crossing(a ** 0.25 * data[a][:, 1], b ** 0.25 * data[b][:, 1], deltas, 0.0, 2.0)
    u = crossing(data[a][:, 2], data[b][:, 2], deltas, 0.0, 2.0)
    est.append((a, b, g, m, u))
    print(f" {a:2d}/{b:2d}   | {g:11.3f} | {m:17.3f} | {u:12.3f}")
print(" N  | chi_F peak")
peaks = {}
for N in Ns:
    peaks[N] = mid[np.argmax(chi_F(N))]
    print(f" {N:2d} | {peaks[N]:.3f}")

fig, ax = plt.subplots(2, 3, figsize=(13, 7))
for N in Ns:
    ax[0, 0].plot(deltas, N ** 0.25 * data[N][:, 1], label=f"N={N}")
    ax[0, 1].plot(deltas, data[N][:, 2], label=f"N={N}")
    ax[0, 2].plot(deltas, N * data[N][:, 0], label=f"N={N}")
    ax[1, 0].plot(deltas, data[N][:, 3], label=f"N={N}")
    ax[1, 1].plot(deltas, data[N][:, 4], label=f"N={N}")
    ax[1, 2].plot(mid, chi_F(N), label=f"N={N}")
titles = [r"$N^{1/4}\langle M^2\rangle$", "Binder cumulant of M", r"$N\,(E_1-E_0)$",
          r"photo entropy $S(\Delta)$", r"$G$ between sites half a chain apart",
          r"fidelity susceptibility per site"]
for a_, t in zip(ax.flat, titles):
    a_.set_title(t)
    a_.set_xlabel(r"$\Delta/\Omega$")
    a_.legend()
fig.tight_layout()
fig.savefig("figures/step1_phase.png", dpi=120)

ch25 = Chain(25)
t = time.time()
ch25.ground(0.6)
print(f"\nN=25 ground state: {time.time() - t:.2f} s (dim {ch25.dim})")
print(f"total {time.time() - t0:.0f} s; {sum(r[1] for r in results)}/{len(results)} checks pass")
np.savez("data/step1_phase.npz", deltas=deltas, Ns=Ns, **{f"N{N}": data[N] for N in Ns})
