"""Step 9b, part 3: the nine test structures in GFN2-xTB, and the table TB vs xTB vs DFT.

GFN2-xTB (Bannwarth, Ehlert, Grimme 2019) is a modern tight-binding method: like our model it
solves a small Hamiltonian, but it adds charge self-consistency, multipoles and dispersion, and
it was fitted to thousands of molecules. It sits between our 1990 model and DFT in cost.

    python model_xtb.py        # dft7324 env (tblite); ~1 min on 18 cores; writes model_xtb.json
    python model_xtb.py table  # only print the table from the saved results

Each structure is relaxed in GFN2-xTB from its TB geometry (ASE BFGS, max force 0.01 eV/A,
electronic temperature 300 K, the GFN2 default). Energies in eV per cluster.
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "2")      # 9 jobs x 2 threads = 18 cores

import json
import time

import numpy as np

import carbon_tb as tb
import structures as S

HARTREE, BOHR = 27.211386245988, 0.529177210903
OUT = "model_xtb.json"


def xtb_point(R):
    """GFN2-xTB energy (eV), forces (eV/A), HOMO-LUMO gap (eV) at positions R (A)."""
    from tblite.interface import Calculator
    calc = Calculator("GFN2-xTB", np.full(len(R), 6), np.asarray(R) / BOHR)
    calc.set("verbosity", 0)
    res = calc.singlepoint()
    eps, occ = res.get("orbital-energies") * HARTREE, res.get("orbital-occupations")
    gap = eps[occ < 1].min() - eps[occ >= 1].max()
    return res.get("energy") * HARTREE, -res.get("gradient") * HARTREE / BOHR, gap


def bond_lengths(R):
    """Mean 6:6 and 6:5 bond lengths of a fullerene (A): bonds between two hexagons, and
    bonds on a pentagon edge."""
    i, j, r = S.bonds(R)
    _, rings = S.rings(R, sizes=(5,))
    pent = [set(p) for p in rings[5]]
    on5 = np.array([any(a in p and b in p for p in pent) for a, b in zip(i, j)])
    return float(r[~on5].mean()), float(r[on5].mean())


def relax_job(job):
    name, R0 = job
    from ase import Atoms
    from ase.optimize import BFGS
    from tblite.ase import TBLite
    t0 = time.time()
    E0 = xtb_point(R0)[0]
    atoms = Atoms("C" * len(R0), positions=R0)
    atoms.calc = TBLite(method="GFN2-xTB", verbosity=0)
    opt = BFGS(atoms, logfile=None, maxstep=0.1)
    opt.run(fmax=0.01, steps=1000)
    R = atoms.positions - atoms.positions.mean(0)
    E, F, gap = xtb_point(R)
    out = {"E_tbgeom": float(E0), "E": float(E), "R": R.tolist(), "steps": opt.nsteps,
           "fmax": float(np.abs(F).max()), "gap": float(gap), "seconds": time.time() - t0,
           "class_tb": S.classify(R0), "class": S.classify(R),
           "rings": {k: int(v) for k, v in S.rings(R, sizes=(3, 4, 5, 6, 7))[0].items() if v},
           "rmsd_from_tb": float(np.sqrt(((R - (R0 - R0.mean(0))) ** 2).sum(1).mean()))}
    if name == "C60 Ih":                          # cost per energy + forces, and the bond lengths
        t = time.perf_counter(); [xtb_point(R) for _ in range(20)]
        out["sec_per_call_xtb"] = (time.perf_counter() - t) / 20
        t = time.perf_counter(); [tb.energy_forces(R0) for _ in range(20)]
        out["sec_per_call_tb"] = (time.perf_counter() - t) / 20
        out["bonds_xtb"], out["bonds_tb"] = bond_lengths(R), bond_lengths(R0)
    return name, out


def table():
    d = np.load("model_isomers.npz")
    names, Eb = list(d["names"]), d["Eb_tb"]
    xtb, dft = json.load(open(OUT)), json.load(open("model_dft.json"))
    E_tb = {n: len(d[f"R{k}"]) * e for k, (n, e) in enumerate(zip(names, Eb))}
    ref = {"C20": "C20 cage", "C60": "C60 Ih"}

    def rel(E, n):
        r = ref[n[:3]]
        return E[n] - E[r] if n in E and r in E else float("nan")

    E_x = {n: v["E"] for n, v in xtb.items()}
    E_d = {}
    for n in names:
        k = f"{n}|PBE/def2-TZVP at PBE geometry" if n.startswith("C20") else f"{n}|PBE/def2-SVP at TB geometry"
        if k in dft:
            E_d[n] = dft[k]["E"]
    E_svp = {n: dft[f"{n}|PBE/def2-SVP relaxed"]["E"] for n in names if n.startswith("C20")}
    print("Energy relative to the C20 cage / the C60 Ih cage (eV per cluster)")
    print(f"{'structure':18s} {'our TB':>8s} {'GFN2-xTB':>9s} {'PBE':>8s}   xTB relaxed to   TB gap  xTB gap")
    rows = []
    for k, n in enumerate(names):
        a, b, c = rel(E_tb, n), rel(E_x, n), rel(E_d, n)
        gap_tb = tb.levels(d[f"R{k}"])[1]
        print(f"{n:18s} {a:+8.2f} {b:+9.2f} {c:+8.2f}   {xtb[n]['class']:9s} "
              f"{xtb[n]['rmsd_from_tb']:4.2f} A  {gap_tb:5.2f}  {xtb[n]['gap']:5.2f}")
        rows.append({"name": n, "tb": a, "xtb": b, "pbe": c, "gap_tb": float(gap_tb), "gap_xtb": xtb[n]["gap"],
                     "class_xtb": xtb[n]["class"], "rmsd": xtb[n]["rmsd_from_tb"]})
    print("PBE: C20 relaxed in PBE/def2-SVP, energies in def2-TZVP; C60 PBE/def2-SVP single points at the TB geometries.")
    print("The small basis flips C20: PBE/def2-SVP gives ring " + ", bowl ".join(
        f"{E_svp[f'C20 {s}'] - E_svp['C20 cage']:+.2f}" for s in ("ring", "bowl")) + " eV (cage lowest).")
    xc = [x for x in ["LDA", "PBE", "r2SCAN", "B3LYP", "PBE0"] if f"C20 cage|{x}/def2-TZVP at PBE geometry" in dft]
    if xc:
        print("\nC20 with five DFT functionals (def2-TZVP, at the PBE geometries), eV relative to the cage")
        print(f"{'':8s}" + "".join(f"{x:>9s}" for x in xc))
        for s in ("ring", "bowl", "cage"):
            print(f"C20 {s:4s}" + "".join(
                f"{dft[f'C20 {s}|{x}/def2-TZVP at PBE geometry']['E'] - dft[f'C20 cage|{x}/def2-TZVP at PBE geometry']['E']:+9.2f}"
                for x in xc))
    c = xtb["C60 Ih"]
    print(f"\nC60 bond lengths 6:6 / 6:5 (A): TB {c['bonds_tb'][0]:.3f} / {c['bonds_tb'][1]:.3f},  "
          f"GFN2-xTB {c['bonds_xtb'][0]:.3f} / {c['bonds_xtb'][1]:.3f},  gas-phase diffraction 1.401 / 1.458")
    print(f"Cost of one energy + forces for C60 (2 threads): TB {1e3 * c['sec_per_call_tb']:.1f} ms, "
          f"GFN2-xTB {1e3 * c['sec_per_call_xtb']:.0f} ms;  PBE/def2-SVP energy alone "
          f"{dft['C60 Ih|PBE/def2-SVP at TB geometry']['seconds']:.0f} s on 18 threads")
    return rows


def main():
    if sys.argv[1:] != ["table"]:
        from concurrent.futures import ProcessPoolExecutor
        d = np.load("model_isomers.npz")
        jobs = [(n, d[f"R{k}"]) for k, n in enumerate(d["names"])]
        t0 = time.time()
        res = {}
        with ProcessPoolExecutor(len(jobs)) as ex:
            for name, out in ex.map(relax_job, jobs):
                res[name] = out
                print(f"{name:18s} {out['steps']:4d} steps, {out['seconds']:5.1f} s, "
                      f"{out['class_tb']} -> {out['class']}, moved {out['rmsd_from_tb']:.2f} A", flush=True)
        json.dump(res, open(OUT, "w"), indent=1)
        print(f"all relaxed in {time.time() - t0:.0f} s\n")
    table()


if __name__ == "__main__":
    main()
