"""Step 9a, part 2: the electron levels of C60 in the model, labeled by symmetry.

Hueckel theory and experiment give a five-fold HOMO (h_u) and a three-fold LUMO (t_1u), then
t_1g. The orbitals here are s, px, py, pz on each atom: s turns like a number, p like a vector.
    python model_levels.py      # ~1 s; writes model_levels.npz
"""
import numpy as np

import carbon_tb as tb
import model_vibrations as MV


def orbital_operation(R, Q):
    """4N x 4N matrix of the point operation Q acting on the (s, px, py, pz) basis."""
    P = R @ Q.T
    perm = np.linalg.norm(P[:, None] - R[None], axis=2).argmin(1)
    O = np.zeros((4 * len(R), 4 * len(R)))
    blk = np.eye(4)
    blk[1:, 1:] = Q
    for i, j in enumerate(perm):
        O[4 * j:4 * j + 4, 4 * i:4 * i + 4] = blk
    return O


def main():
    R = np.load("model_vibrations.npz")["R"]
    eps, V = np.linalg.eigh(tb.hamiltonian(R))
    _, found = MV.S.rings(R, sizes=(5, 6))
    pent = sorted(found[5], key=min)[0]
    hexa = sorted(found[6], key=min)[0]
    c5, c3 = R[list(pent)].mean(0), R[list(hexa)].mean(0)
    in_pent = {frozenset((a, b)) for p in found[5] for a in p for b in p if a != b}
    i, j, _ = MV.S.bonds(R)
    a, b = next((a, b) for a, b in zip(i, j) if frozenset((a, b)) not in in_pent)
    c2 = 0.5 * (R[a] + R[b])
    ops = [orbital_operation(R, Q) for Q in [np.eye(3), MV.rot(c5, 2 * np.pi / 5), MV.rot(c5, 4 * np.pi / 5),
                                             MV.rot(c3, 2 * np.pi / 3), MV.rot(c2, np.pi)]]
    inv = orbital_operation(R, -np.eye(3))
    groups, start = [], 0
    for k in range(1, len(eps) + 1):
        if k == len(eps) or eps[k] - eps[start] > 1e-6:
            groups.append(list(range(start, k)))
            start = k
    rows = []
    for g in groups:
        chi = np.array([np.trace(V[:, g].T @ O @ V[:, g]) for O in ops])
        name, err = MV.label(chi, np.trace(V[:, g].T @ inv @ V[:, g]) / len(g))
        rows.append((eps[g].mean(), len(g), name.lower(), err, g[0]))
    homo = next(k for k, r in enumerate(rows) if r[4] <= 119 < r[4] + r[1])
    print(f"{len(rows)} distinct levels; worst character mismatch {max(r[3] for r in rows):.1e}")
    for k in range(homo - 3, homo + 4):
        e, d, name, _, first = rows[k]
        tag = " <- HOMO" if k == homo else " <- LUMO" if k == homo + 1 else ""
        print(f"  {e:8.3f} eV  {d}-fold  {name}{tag}")
    print(f"gap {rows[homo + 1][0] - rows[homo][0]:.3f} eV")
    np.savez("model_levels.npz", eps=eps, V=V, labels=np.array([r[2] for r in rows]),
             level=np.array([r[0] for r in rows]), deg=np.array([r[1] for r in rows]), homo=homo)


if __name__ == "__main__":
    main()
