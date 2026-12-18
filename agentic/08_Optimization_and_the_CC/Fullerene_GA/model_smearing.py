"""Step 9c: does an electronic temperature help the search?

With integer occupations (kT = 0) the energy has a kink wherever the HOMO-LUMO gap closes,
and the forces there are not the slope of the energy. Open, chain-heavy clusters, which the
searches pass through all the time, often have no gap. With Fermi-Dirac occupations at
kT > 0 the energy is the Mermin free energy and the forces are exact everywhere
(carbon_tb.energy_forces(R, kT)).

Test: the same random 60-atom starts as Step 4, relaxed at kT = 0, 0.1 and 0.3 eV. A run at
kT > 0 is then relaxed again at kT = 0 from where it stopped, so every final energy is the
plain model's. Compare the final energies, how often L-BFGS stopped on a failed line search,
and the cost.

    python model_smearing.py [starts=360]     # ~5 min on 18 cores
Writes model_smearing.npz.
"""
import parallel  # first: one BLAS thread per process

import sys
import numpy as np
from scipy.optimize import minimize

import carbon_tb as tb
import structures as st

FMAX = 1e-3
KTS = (0.0, 0.1, 0.3)


def relax_kT(R, kT, maxiter=4000):
    calls = [0]

    def fun(x):
        calls[0] += 1
        E, F = tb.energy_forces(x.reshape(-1, 3), kT)
        return E, -F.ravel()
    res = minimize(fun, R.ravel(), jac=True, method="L-BFGS-B",
                   options=dict(gtol=FMAX, ftol=0.0, maxiter=maxiter, maxcor=30))
    return res.x.reshape(-1, 3), calls[0], res.success, "ABNORMAL" in str(res.message)


def one(task):
    seed, kT = task
    rng = np.random.default_rng(60000 + seed)
    R0 = st.random_cluster(60, rng, 1.25 * 60 ** (1 / 3))
    gap0 = tb.levels(R0)[1]
    R, calls, ok, abnormal = relax_kT(R0, kT)
    if kT > 0:                                   # finish in the plain model
        R, c2, ok, abnormal2 = relax_kT(R, 0.0)
        calls += c2
    E = tb.binding(tb.energy(R), 60)
    return dict(seed=seed, kT=kT, Eb=E, calls=calls, ok=ok, abnormal=abnormal, gap0=gap0,
                gap=tb.levels(R)[1], cls=st.classify(R), z3=int((st.coordination(R) == 3).sum()))


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 360
    tasks = [(s, kT) for kT in KTS for s in range(n)]
    out = parallel.run(one, tasks, f"{n} starts x {len(KTS)} temperatures", chunksize=4)
    E_ref = tb.binding(tb.energy(np.load("c60_ref.npy")), 60)
    keys = ["seed", "kT", "Eb", "calls", "ok", "abnormal", "gap0", "gap", "z3"]
    arr = {k: np.array([o[k] for o in out]) for k in keys}
    arr["cls"] = np.array([o["cls"] for o in out])
    print(f"random starts with no gap (< 0.05 eV): {np.mean(arr['gap0'][arr['kT'] == 0] < 0.05):.0%}")
    print("kT (eV)  median above C60  best above C60  3-coordinated atoms (median)  line-search failures  calls (median)")
    for kT in KTS:
        m = arr["kT"] == kT
        dE = arr["Eb"][m] - E_ref
        print(f"{kT:6.1f}   {np.median(dE):+.3f}           {dE.min():+.3f}          {np.median(arr['z3'][m]):5.0f}"
              f"                         {arr['abnormal'][m].mean():5.1%}              {np.median(arr['calls'][m]):6.0f}")
    # paired: the same start with and without the temperature
    for kT in KTS[1:]:
        d = arr["Eb"][arr["kT"] == kT] - arr["Eb"][arr["kT"] == 0]
        print(f"kT = {kT}: lower than the kT = 0 run from the same start in {np.mean(d < -1e-4):.0%}, "
              f"higher in {np.mean(d > 1e-4):.0%}; mean change {d.mean():+.4f} eV/atom")
    np.savez("model_smearing.npz", E_ref=E_ref, **arr)


if __name__ == "__main__":
    main()
