"""Step 9b, part 2: DFT energies for the test set (PySCF; run in the dft7324 conda env).

    python model_dft.py c20      # relax the C20 ring, bowl and cage in DFT (3 jobs x 6 threads)
    python model_dft.py c60      # DFT single points on the 6 C60 structures at their TB geometries
    python model_dft.py c20xc    # C20 at the DFT geometries with five functionals, def2-TZVP (~4 min)

Default level: PBE / def2-SVP with density fitting, restricted closed shell. Results go to
model_dft.json, one entry per structure and method, written as each job finishes, so a
stopped run keeps what it has. Energies in eV; geometries in Angstrom.
"""
import json
import os
import sys
import time

THREADS = {"c20": 6, "c60": 18, "c20xc": 18}
os.environ.setdefault("OMP_NUM_THREADS", str(THREADS.get(sys.argv[1] if len(sys.argv) > 1 else "c60", 18)))

import numpy as np

HARTREE, BOHR = 27.211386245988, 0.529177210903
OUT = "model_dft.json"


def load_results():
    return json.load(open(OUT)) if os.path.exists(OUT) else {}


def save_result(key, value):
    res = load_results()
    res[key] = value
    json.dump(res, open(OUT, "w"), indent=1)


SIGMA = 0.005                                  # Hartree (0.136 eV): Fermi smearing for small-gap structures


def scf(R, xc="PBE", basis="def2-svp", dm0=None, grad=False, smear=False):
    """Restricted Kohn-Sham energy (eV). With smear=True, or when 60 plain cycles do not
    converge, the occupations are Fermi-Dirac at SIGMA and the energy is E - sigma S / 2,
    the usual estimate of the zero-smearing energy. (Open, chain-rich C60 structures need it:
    plain SCF was still going after 4 min, 12/17.)"""
    from pyscf import gto, dft
    from pyscf.scf import smearing        # the function smearing(mf, sigma, method)
    mol = gto.M(atom=[("C", r) for r in R], basis=basis, unit="Angstrom", verbose=0)
    mf = dft.RKS(mol).density_fit()
    mf.xc, mf.conv_tol, mf.max_cycle = xc, 1e-9, 60
    if not smear:
        e = mf.kernel(dm0=dm0)
    if smear or not mf.converged:
        dm0 = mf.make_rdm1() if not smear else dm0
        mf = smearing(mf, sigma=SIGMA, method="fermi")
        mf.max_cycle = 150
        mf.kernel(dm0=dm0)
        e, smear = mf.e_zero, True
    out = {"E": e * HARTREE, "converged": bool(mf.converged), "nao": mol.nao,
           "smearing_eV": SIGMA * HARTREE if smear else 0.0}
    mo_e, occ = mf.mo_energy, mf.mo_occ
    out["gap"] = float((mo_e[occ < 1].min() - mo_e[occ >= 1].max()) * HARTREE)
    if grad:
        out["F"] = -mf.nuc_grad_method().kernel() * HARTREE / BOHR
    return out, mf.make_rdm1()


def relax_job(args):
    """BFGS (ASE) on the DFT forces, from the TB geometry, down to max force 0.02 eV/A."""
    name, R0 = args
    from pyscf import lib
    lib.num_threads(THREADS["c20"])
    from ase import Atoms
    from ase.optimize import BFGS
    from ase.calculators.calculator import Calculator, all_changes

    class DFT(Calculator):
        implemented_properties = ["energy", "forces"]
        dm = None

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            out, self.dm = scf(atoms.positions, dm0=self.dm, grad=True)
            self.results = {"energy": out["E"], "forces": out["F"]}
            self.last = out

    t0 = time.time()
    atoms = Atoms("C" * len(R0), positions=R0)
    atoms.calc = DFT()
    first = atoms.get_potential_energy()
    opt = BFGS(atoms, logfile=f"model_dft_{name.replace(' ', '_')}.log", maxstep=0.1)
    opt.run(fmax=0.02, steps=200)
    return name, {"E_tbgeom": first, "E": atoms.get_potential_energy(), "R": atoms.positions.tolist(),
                  "steps": opt.nsteps, "fmax": float(np.abs(atoms.get_forces()).max()),
                  "gap": atoms.calc.last["gap"], "seconds": time.time() - t0}


def main():
    what = sys.argv[1]
    d = np.load("model_isomers.npz")
    names = list(d["names"])
    R = {n: d[f"R{k}"] for k, n in enumerate(names)}
    if what == "c20":
        from concurrent.futures import ProcessPoolExecutor
        jobs = [(n, R[n]) for n in names if n.startswith("C20")]
        with ProcessPoolExecutor(len(jobs)) as ex:
            for name, res in ex.map(relax_job, jobs):
                save_result(f"{name}|PBE/def2-SVP relaxed", res)
                print(f"{name}: E = {res['E']:.4f} eV after {res['steps']} steps (TB geometry {res['E_tbgeom']:.4f}), "
                      f"gap {res['gap']:.2f} eV, {res['seconds']:.0f} s", flush=True)
    elif what == "c60":
        from pyscf import lib
        lib.num_threads(THREADS["c60"])
        for n in names:
            if not n.startswith("C60") or f"{n}|PBE/def2-SVP at TB geometry" in load_results():
                continue
            import carbon_tb as tb
            t0 = time.time()
            out, _ = scf(R[n], smear=tb.levels(R[n])[1] < 0.5)    # TB gap < 0.5 eV: the open structures
            out["seconds"] = time.time() - t0
            save_result(f"{n}|PBE/def2-SVP at TB geometry", out)
            print(f"{n}: E = {out['E']:.4f} eV, gap {out['gap']:.2f} eV, converged {out['converged']}, "
                  f"smearing {out['smearing_eV']:.3f} eV, {out['seconds']:.0f} s", flush=True)
    elif what == "c20xc":
        from pyscf import lib
        lib.num_threads(THREADS["c20xc"])
        res = load_results()
        # PySCF names: "LDA" alone is Slater exchange with NO correlation, so LDA is spelled out
        # (SVWN5). B3LYP is libxc's, with VWN-RPA correlation (the Gaussian convention).
        for xc, code in [("LDA", "SLATER,VWN5"), ("PBE", "PBE"), ("r2SCAN", "R2SCAN"), ("B3LYP", "B3LYP"), ("PBE0", "PBE0")]:
            for n in [k for k in names if k.startswith("C20")]:
                key = f"{n}|{xc}/def2-TZVP at PBE geometry"
                if key in load_results():
                    continue
                t0 = time.time()
                out, _ = scf(np.array(res[f"{n}|PBE/def2-SVP relaxed"]["R"]), xc=code, basis="def2-tzvp")
                out["seconds"] = time.time() - t0
                save_result(key, out)
                print(f"{key}: E = {out['E']:.4f} eV, gap {out['gap']:.2f}, {out['seconds']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
