"""Step 9b, part 1: the test set of structures, relaxed in the tight-binding model.

C20: ring, bowl and cage, the classic test where even high-level methods disagree.
C60: the Ih cage, its Stone-Wales isomer (one bond turned by 90 degrees), and the end states
of the searches: GA seed 3 (a cage with fused pentagons), GA seed 2 (an open sheet), the
best anneal and the best random relaxation.

    python model_isomers.py        # ~5 s; writes model_isomers.npz
Every structure is relaxed to max force 1e-4 eV/A; a tiny random push first breaks any
symmetry, so DFT can later relax it to a true minimum.
"""
import numpy as np

import carbon_tb as tb
import structures as S


def stone_wales(R):
    """Turn one hexagon-hexagon bond of C60 by 90 degrees about the radial axis through its middle."""
    _, found = S.rings(R, sizes=(5,))
    in_pent = {frozenset((a, b)) for p in found[5] for a in p for b in p if a != b}
    i, j, _ = S.bonds(R)
    a, b = next((a, b) for a, b in zip(i, j) if frozenset((a, b)) not in in_pent)
    m = 0.5 * (R[a] + R[b])
    n = m / np.linalg.norm(m)
    K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    Q = np.eye(3) + K + K @ K * (1 - 0)               # 90 degrees: sin = 1, 1 - cos = 1
    R = R.copy()
    for k in (a, b):
        R[k] = m + Q @ (R[k] - m)
    return R


def c20_ring_best():
    """The lowest ring the C20 anneals found (alternating bond lengths). A ring built as a
    perfect circle relaxes to equal bonds instead, 0.025 eV/atom higher."""
    d = np.load("step5_C20.npz", allow_pickle=True)
    rings = np.nonzero(d["cls"] == "ring")[0]
    return d["R"][rings[np.argmin(d["Eb"][rings])]]


def relaxed(R, rng):
    R = np.asarray(R, float) + rng.normal(0, 0.005, np.shape(R))
    R, E, info = S.relax(R, fmax=1e-4)
    return R - R.mean(0), tb.binding(E, len(R))


def main():
    rng = np.random.default_rng(0)
    c60 = np.load("c60_ref.npy")
    ga = {s: np.load(f"ga_runs/C60_mu0.0_seed{s}.npz") for s in (2, 3)}
    an = np.load("step5_C60.npz")
    ms = np.load("step4_results.npz", allow_pickle=True)
    start = {
        "C20 ring": c20_ring_best(),
        "C20 bowl": S.c20_bowl(c60),
        "C20 cage": S.c20_cage(),
        "C60 Ih": c60,
        "C60 Stone-Wales": stone_wales(c60 - c60.mean(0)),
        "C60 GA seed 3": ga[3]["best"][-1],
        "C60 GA seed 2": ga[2]["best"][-1],
        "C60 best anneal": an["R"][np.argmin(an["Eb"])],
        "C60 best random": ms["best60"],
    }
    names, Rs, Eb = [], [], []
    for name, R in start.items():
        R, e = relaxed(R, rng)
        nr, _ = S.rings(R, sizes=(3, 4, 5, 6, 7))
        print(f"{name:18s} E_b = {e:+.4f} eV/atom   {S.classify(R):9s} "
              + " ".join(f"{k}-rings {v}" for k, v in nr.items() if v), flush=True)
        names.append(name); Rs.append(R); Eb.append(e)
    e60 = Eb[names.index("C60 Ih")]
    for n, e in zip(names, Eb):
        if n.startswith("C60"):
            print(f"  {n:18s} {e - e60:+.4f} eV/atom above Ih = {60 * (e - e60):+.2f} eV")
    np.savez("model_isomers.npz", names=np.array(names), Eb_tb=np.array(Eb),
             **{f"R{k}": R for k, R in enumerate(Rs)})


if __name__ == "__main__":
    main()
