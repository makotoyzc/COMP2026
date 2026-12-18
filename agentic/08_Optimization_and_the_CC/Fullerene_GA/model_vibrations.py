"""Step 9a: how good is the energy model? The vibrations of C60, against experiment.

C60 has 174 vibrations in 46 distinct frequencies. Only 14 can be seen directly: the four
T1u modes in infrared absorption and the two Ag and eight Hg modes in Raman scattering.
Their frequencies are a sharp test of the model's forces near the minimum.

    python model_vibrations.py            # ~10 s: Hessian, frequencies, symmetry labels
Writes model_vibrations.npz (all modes) and model_vibrations.png.

Method: relax C60 tightly, build the Hessian by central differences of the analytic forces
(h = 1e-4 A), diagonalize the mass-weighted Hessian, and label each degenerate set by its
characters under the icosahedral operations (E, C5, C5^2, C3, C2, inversion), which are
found from the cage itself: C5 axes through pentagon centers, C3 through hexagon centers,
C2 through the midpoints of hexagon-hexagon bonds.
"""
import numpy as np
from scipy.optimize import minimize

import carbon_tb as tb
import structures as S

M_C = 12.011                                  # amu, natural carbon (as in the measured C60)
TO_CM = 521.4709                              # sqrt(eV / (A^2 amu)) -> cm^-1
PHI = (1 + 5 ** 0.5) / 2
# Ih characters of the proper classes (E, C5, C5^2, C3, C2); g/u from the inversion
TABLE = {"A": (1, 1, 1, 1, 1), "T1": (3, PHI, 1 - PHI, 0, -1), "T2": (3, 1 - PHI, PHI, 0, -1),
         "G": (4, -1, -1, 1, 0), "H": (5, 0, 0, -1, 1)}
# Experiment, cm^-1: IR (Kraetschmer et al. 1990; Bethune et al. 1991) and Raman (Bethune et al. 1991)
EXP = {"T1u": [527, 576, 1183, 1429], "Ag": [496, 1470],
       "Hg": [273, 437, 710, 774, 1099, 1250, 1428, 1575]}


def relaxed_c60():
    R0 = np.load("c60_ref.npy")

    def fun(x):
        E, F = tb.energy_forces(x.reshape(-1, 3))
        return E, -F.ravel()
    res = minimize(fun, R0.ravel(), jac=True, method="L-BFGS-B",
                   options=dict(gtol=1e-9, ftol=0.0, maxiter=20000, maxcor=50))
    R = res.x.reshape(-1, 3)
    return R - R.mean(0), np.abs(res.jac).max()


def hessian(R, h=1e-4):
    n = R.size
    H = np.zeros((n, n))
    for k in range(n):
        Rp, Rm = R.copy().ravel(), R.copy().ravel()
        Rp[k] += h
        Rm[k] -= h
        Fp = tb.energy_forces(Rp.reshape(-1, 3))[1].ravel()
        Fm = tb.energy_forces(Rm.reshape(-1, 3))[1].ravel()
        H[k] = -(Fp - Fm) / (2 * h)
    return 0.5 * (H + H.T)


def rot(axis, ang):
    a = axis / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def operation(R, Q):
    """3N x 3N matrix of the point operation Q (3 x 3) acting on displacements."""
    P = R @ Q.T
    d = np.linalg.norm(P[:, None, :] - R[None, :, :], axis=2)
    perm = d.argmin(1)
    assert d.min(1).max() < 1e-3 and len(set(perm)) == len(R), "not a symmetry of this cage"
    O = np.zeros((R.size, R.size))
    for i, j in enumerate(perm):
        O[3 * j:3 * j + 3, 3 * i:3 * i + 3] = Q
    return O


def symmetry_ops(R):
    _, found = S.rings(R, sizes=(5, 6))
    pent = [np.array(sorted(c)) for c in found[5]]
    hexa = [np.array(sorted(c)) for c in found[6]]
    in_pent = {frozenset((a, b)) for p in pent for a in p for b in p if np.linalg.norm(R[a] - R[b]) < S.BOND}
    i, j, _ = S.bonds(R)
    hh = [(a, b) for a, b in zip(i, j) if frozenset((a, b)) not in in_pent]
    c5 = R[pent[0]].mean(0)
    c3 = R[hexa[0]].mean(0)
    c2 = 0.5 * (R[hh[0][0]] + R[hh[0][1]])
    ops = [np.eye(3), rot(c5, 2 * np.pi / 5), rot(c5, 4 * np.pi / 5), rot(c3, 2 * np.pi / 3), rot(c2, np.pi)]
    return [operation(R, Q) for Q in ops], operation(R, -np.eye(3)), (len(pent), len(hexa), len(hh))


def label(chi, chi_i):
    d = round(chi[0])
    best = min(TABLE, key=lambda k: np.abs(np.array(TABLE[k]) - chi).max())
    err = np.abs(np.array(TABLE[best]) - chi).max()
    return best + ("g" if chi_i > 0 else "u"), err


def main():
    R, fres = relaxed_c60()
    print(f"relaxed C60: E_b = {tb.binding(tb.energy(R), 60):+.6f} eV/atom, max residual force {fres:.1e} eV/A")
    H = hessian(R)
    w2, V = np.linalg.eigh(H / M_C)
    nu = TO_CM * np.sign(w2) * np.sqrt(np.abs(w2))
    ops, inv, counts = symmetry_ops(R)
    print(f"faces: {counts[0]} pentagons, {counts[1]} hexagons, {counts[2]} hexagon-hexagon bonds")
    # group degenerate levels (within 0.5 cm^-1; the zero modes together)
    groups, start = [], 0
    for k in range(1, len(nu) + 1):
        if k == len(nu) or abs(nu[k] - nu[start]) > 0.5:
            groups.append(list(range(start, k)))
            start = k
    rows = []
    for g in groups:
        Vg = V[:, g]
        chi = np.array([np.trace(Vg.T @ O @ Vg) for O in ops])
        chi_i = np.trace(Vg.T @ inv @ Vg) / len(g)
        name, err = label(chi, chi_i)
        rows.append((nu[g].mean(), len(g), name, err))
    zero = [r for r in rows if abs(r[0]) < 5]
    vib = [r for r in rows if abs(r[0]) >= 5]
    print(f"{sum(r[1] for r in zero)} zero modes ({', '.join(r[2] for r in zero)}), "
          f"{len(vib)} distinct vibrations, {sum(r[1] for r in vib)} in all; worst character mismatch "
          f"{max(r[3] for r in rows):.1e}")
    count = {}
    for r in vib:
        count[r[2]] = count.get(r[2], 0) + 1
    print("irreps:", ", ".join(f"{count[k]}{k}" for k in ["Ag", "T1g", "T2g", "Gg", "Hg", "Au", "T1u", "T2u", "Gu", "Hu"] if k in count))
    print(f"lowest {vib[0][0]:.0f} ({vib[0][2]}), highest {vib[-1][0]:.0f} cm^-1 ({vib[-1][2]})")

    print("\nmode   TB (cm^-1)  exp (cm^-1)  TB/exp")
    cmp = []
    for name, exp in EXP.items():
        tbv = sorted(r[0] for r in vib if r[2] == name)
        assert len(tbv) == len(exp), (name, tbv)
        for k, (a, b) in enumerate(zip(tbv, exp)):
            print(f"{name}({k + 1})  {a:9.0f}  {b:10.0f}   {a / b:6.3f}")
            cmp.append((name, k + 1, a, b))
    ratio = np.array([a / b for *_, a, b in cmp])
    print(f"\n14 active modes: TB/exp from {ratio.min():.3f} to {ratio.max():.3f}, "
          f"mean |error| {np.mean(np.abs(ratio - 1)) * 100:.1f} %, mean ratio {ratio.mean():.3f}")
    np.savez("model_vibrations.npz", R=R, nu=nu, V=V, groups=np.array([len(g) for g in groups]),
             labels=np.array([r[2] for r in rows]), freq=np.array([r[0] for r in rows]),
             cmp_name=np.array([c[0] for c in cmp]), cmp_k=np.array([c[1] for c in cmp]),
             cmp_tb=np.array([c[2] for c in cmp]), cmp_exp=np.array([c[3] for c in cmp]))
    plot(rows, cmp)


def plot(rows, cmp):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    col = {"T1u": "C0", "Ag": "C3", "Hg": "C2"}
    for name, k, t, e in cmp:
        a.plot(e, t, "o", color=col[name], ms=7)
    lim = [200, 1700]
    a.plot(lim, lim, "k-", lw=1)
    a.set_xlim(lim); a.set_ylim(lim)
    a.set_xlabel("experiment (cm$^{-1}$)"); a.set_ylabel("tight binding (cm$^{-1}$)")
    for name in col:
        a.plot([], [], "o", color=col[name], label={"T1u": "IR, T$_{1u}$", "Ag": "Raman, A$_g$", "Hg": "Raman, H$_g$"}[name])
    a.legend(frameon=False)
    a.set_title("The 14 modes you can measure")
    for f, d, name, _ in rows:
        if abs(f) >= 5:
            b.vlines(f, 0, d, color=col.get(name, "0.6"), lw=1.5)
    b.set_xlabel("frequency (cm$^{-1}$)"); b.set_ylabel("degeneracy")
    b.set_title("All 46 vibrations in the model")
    fig.tight_layout()
    fig.savefig("model_vibrations.png", dpi=150)


if __name__ == "__main__":
    main()
