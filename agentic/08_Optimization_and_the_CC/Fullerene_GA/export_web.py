"""Export the saved C60 search and multistart results for a static website."""

import json
from itertools import permutations
from pathlib import Path
import sys

import numpy as np

# Import the repository's geometry helpers without creating bytecode files.
sys.dont_write_bytecode = True
import structures as st


ROOT = Path(__file__).resolve().parent
RUN = "ga_runs/C60_mu0.0_seed1.npz"


def ordered_pentagon(atoms, neighbors):
    """Put the five atom indices in cyclic bond order for the viewer."""
    start, *rest = sorted(map(int, atoms))
    for path in permutations(rest):
        cycle = (start, *path)
        if all(b in neighbors[a] for a, b in zip(cycle, (*path, start))):
            return list(cycle)
    raise ValueError(f"No five-edge cycle found for atoms {sorted(atoms)}")


def geometry(coords):
    i, j, _ = st.bonds(coords)
    bonds = np.column_stack((i, j)).tolist()
    neighbors = [set() for _ in coords]
    for a, b in bonds:
        neighbors[a].add(b)
        neighbors[b].add(a)

    counts, rings = st.rings(coords, sizes=(5, 6, 7))
    pentagons = sorted(ordered_pentagon(atoms, neighbors) for atoms in rings[5])
    centered = coords - coords.mean(axis=0)
    return {
        "coords_angstrom": centered.round(3).tolist(),
        "bonds": bonds,
        "ring_counts": counts,
        "pentagons": pentagons,
    }


def ga_history():
    with np.load(ROOT / RUN) as run:
        frames = [
            {
                "mating": int(mating),
                "energy_eV_per_atom": round(float(energy), 6),
                **geometry(coords),
            }
            for mating, energy, coords in zip(
                run["best_at"], run["best_E"], run["best"], strict=True
            )
        ]
        return {
            "source": RUN,
            "seed": int(run["seed"]),
            "mutation_probability": float(run["mu"]),
            "bond_cutoff_angstrom": st.BOND,
            "frames": frames,
            "best_energy_eV_per_atom": run["Emin"].round(6).tolist(),
        }


def c60_reference(energy):
    coords = np.load(ROOT / "c60_ref.npy")
    _, _, lengths = st.bonds(coords)
    short, long = np.unique(lengths.round(4)).tolist()
    return {
        **geometry(coords),
        "bond_cutoff_angstrom": st.BOND,
        "energy_eV_per_atom": energy,
        "bond_lengths_angstrom": {"pentagon_edge": long, "hexagon_hexagon_edge": short},
    }


def random_multistart():
    with np.load(ROOT / "step4_results.npz") as data:
        return {
            "sizes": [*data["sizes"].tolist(), len(data["best60"])],
            "energies_eV_per_atom": [
                *data["Eb"].round(6).tolist(),
                data["Eb60"].round(6).tolist(),
            ],
            "c20_isomer_names": ["ring", "bowl", "cage"],
            "c20_isomer_energies_eV_per_atom": data["E20"].round(6).tolist(),
            "c60_ref_energy_eV_per_atom": round(float(data["E_ref"]), 6),
        }


GA_SEEDS = (1, 2, 3, 4, 5)
T0_ANNEAL = 4000.0          # K, as in step5_anneal.py
RECORD_EVERY = 200          # MD steps between saved frames of the recorded anneal


def fused_pentagon_pairs(coords):
    _, rings = st.rings(coords, sizes=(5,))
    pents = [set(p) for p in rings[5]]
    return sum(len(a & b) == 2 for i, a in enumerate(pents) for b in pents[i + 1:])


def describe(coords, energy, E_ref):
    z = st.coordination(coords)
    return {
        **geometry(coords),
        "energy_eV_per_atom": round(float(energy), 5),
        "above_c60_eV_per_atom": round(float(energy - E_ref), 5),
        "two_bonded_atoms": int((z == 2).sum()),
        "fused_pentagon_pairs": fused_pentagon_pairs(coords),
    }


def searches():
    """Steps 4-7 at equal cost: every multistart, anneal and GA ecology, as energies above
    the target against energy+force calls."""
    s4 = np.load(ROOT / "step4_results.npz")
    E_ref = float(s4["E_ref"])
    k20 = list(s4["sizes"]).index(20)
    out = {
        "c60_energy_eV_per_atom": round(E_ref, 6),
        "c20_isomers_eV_per_atom": dict(zip(["ring", "bowl", "cage"], s4["E20"].round(6).tolist())),
        "multistart": {
            "c60": {"energy": s4["Eb60"].round(5).tolist(), "calls": s4["nfev60"].tolist()},
            "c20": {"energy": s4["Eb"][k20].round(5).tolist(), "calls": s4["nfev"][k20].tolist()},
        },
        "anneal": {"T0_kelvin": T0_ANNEAL},
        "ga": [],
    }
    for N in (20, 60):
        d = np.load(ROOT / f"step5_C{N}.npz")
        out["anneal"][f"c{N}"] = {"md_steps": d["steps"].tolist(), "calls": d["calls"].tolist(),
                                  "energy": d["Eb"].round(5).tolist(), "class": d["cls"].tolist()}
    for seed in GA_SEEDS:
        g = np.load(ROOT / f"ga_runs/C60_mu0.0_seed{seed}.npz")
        calls, Emin = g["calls"], g["Emin"]
        # the best energy only changes now and then: keep the steps and the last point
        keep = np.unique(np.r_[0, np.flatnonzero(np.diff(Emin) != 0) + 1, len(Emin) - 1])
        out["ga"].append({"seed": seed, "found": bool(g["found"]), "matings": int(g["matings"]),
                          "seconds": round(float(g["seconds"])), "calls_total": int(calls[-1]),
                          "calls": calls[keep].tolist(), "mating": (keep + 1).tolist(),
                          "above_c60": (Emin[keep] - E_ref).round(5).tolist()})
    return out


def gallery():
    """What each search ends with, for the viewer."""
    E_ref = float(np.load(ROOT / "step4_results.npz")["E_ref"])
    s4 = np.load(ROOT / "step4_results.npz")
    a60 = np.load(ROOT / "step5_C60.npz")
    b = int(np.argmin(a60["Eb"]))
    ga = {s: np.load(ROOT / f"ga_runs/C60_mu0.0_seed{s}.npz") for s in GA_SEEDS}
    items = [
        ("ga1", "Genetic algorithm, seeds 1, 4, 5: C₆₀", ga[1]["best"][-1], ga[1]["best_E"][-1]),
        ("ga3", "Genetic algorithm, seed 3: stuck cage", ga[3]["best"][-1], ga[3]["best_E"][-1]),
        ("ga2", "Genetic algorithm, seed 2: open sheet", ga[2]["best"][-1], ga[2]["best_E"][-1]),
        ("anneal", f"Best of 54 anneals ({int(a60['steps'][b]):,} MD steps)", a60["R"][b], a60["Eb"][b]),
        ("multistart", "Best of 720 random relaxations", s4["best60"], s4["Eb60"].min()),
    ]
    return {"c60_energy_eV_per_atom": round(E_ref, 6),
            "items": [{"key": k, "label": lab, **describe(R, E, E_ref)} for k, lab, R, E in items]}


def anneal_path(every=5):
    """The recorded 100,000-step C60 anneal: one frame per 1,000 MD steps, then the relaxed end."""
    import carbon_tb as tb
    d = np.load(ROOT / "step5_C60.npz")
    rec = int(np.flatnonzero((d["steps"] == 100000) & (d["seed"] % 1000 == 0))[0])
    steps = int(d["steps"][rec])
    frames = []
    for k in range(0, len(d["path"]), every):
        R = d["path"][k]
        frames.append({"md_step": k * RECORD_EVERY,
                       "temperature_kelvin": round(T0_ANNEAL * (1 - k * RECORD_EVERY / steps)),
                       "energy_eV_per_atom": round(float(tb.binding(tb.energy(R), len(R))), 4),
                       **geometry(R)})
    R = d["R"][rec]
    frames.append({"md_step": steps, "temperature_kelvin": 0, "relaxed": True,
                   "energy_eV_per_atom": round(float(d["Eb"][rec]), 4), **geometry(R)})
    return {"md_steps": steps, "T0_kelvin": T0_ANNEAL,
            "c60_energy_eV_per_atom": round(float(d["target"]), 6), "frames": frames}


def model_vibrations():
    """Step 9: every distinct C60 vibration in the model with one displacement pattern of its
    degenerate set (for animation), and the measured frequency where there is one."""
    d = np.load(ROOT / "model_vibrations.npz")
    R, V = d["R"], d["V"]
    first = np.concatenate(([0], np.cumsum(d["groups"])[:-1]))
    exp = {(str(n), int(k)): int(e) for n, k, e in zip(d["cmp_name"], d["cmp_k"], d["cmp_exp"])}
    count, modes = {}, []
    for s, g, lab, f in zip(first, d["groups"], d["labels"], d["freq"]):
        if abs(f) < 5:                                # the 6 translations and rotations
            continue
        lab = str(lab)
        count[lab] = count.get(lab, 0) + 1
        u = V[:, s].reshape(-1, 3)                   # one mass: displacements have this shape
        modes.append({"label": lab, "n": count[lab], "cm1": round(float(f), 1), "deg": int(g),
                      "seen_in": "IR" if lab == "T1u" else "Raman" if lab in ("Ag", "Hg") else None,
                      "exp_cm1": exp.get((lab, count[lab])),
                      "displacement": (u / np.abs(u).max()).round(3).tolist()})
    return {"note": "displacement: largest atom moves 1 (arbitrary unit); one member of each degenerate set",
            **geometry(R), "modes": modes}


def model_levels(around=4):
    """Step 9: the C60 electron levels in the model, labeled by symmetry, and the orbitals next
    to the gap on each atom: its s part and its p part along the radius (the pi part)."""
    d = np.load(ROOT / "model_levels.npz")
    R = np.load(ROOT / "model_vibrations.npz")["R"]
    R = R - R.mean(0)
    rhat = R / np.linalg.norm(R, axis=1, keepdims=True)
    homo = int(d["homo"])
    first = np.concatenate(([0], np.cumsum(d["deg"])[:-1]))
    levels = [{"eV": round(float(e), 4), "deg": int(g), "label": str(lab), "occupied": k <= homo}
              for k, (e, g, lab) in enumerate(zip(d["level"], d["deg"], d["labels"]))]
    orbitals = []
    for k in range(homo - around + 1, homo + around + 1):
        c = d["V"][:, first[k]].reshape(-1, 4)
        p_rad = (c[:, 1:] * rhat).sum(1)
        orbitals.append({"level": k, "label": levels[k]["label"], "eV": levels[k]["eV"],
                         "s": c[:, 0].round(4).tolist(), "p_radial": p_rad.round(4).tolist(),
                         "pi_weight": round(float((p_rad ** 2).sum()), 4)})
    return {"homo": homo, "gap_eV": round(levels[homo + 1]["eV"] - levels[homo]["eV"], 4),
            **geometry(R), "levels": levels, "orbitals": orbitals}


def model_isomers():
    """Step 9: the nine test structures in three energy models (our TB, GFN2-xTB, PBE)."""
    sys.path.insert(0, str(ROOT))
    import model_xtb
    d = np.load(ROOT / "model_isomers.npz")
    dft = json.loads((ROOT / "model_dft.json").read_text())
    rows = model_xtb.table()
    for k, r in enumerate(rows):
        r.update({key: (None if not np.isfinite(r[key]) else round(r[key], 3)) for key in ("tb", "xtb", "pbe")})
        r.update(geometry(d[f"R{k}"]))
    xc = {x: {s: round(dft[f"C20 {s}|{x}/def2-TZVP at PBE geometry"]["E"]
                       - dft[f"C20 cage|{x}/def2-TZVP at PBE geometry"]["E"], 3) for s in ("ring", "bowl")}
          for x in ["LDA", "PBE", "r2SCAN", "B3LYP", "PBE0"]}
    x = json.loads((ROOT / "model_xtb.json").read_text())["C60 Ih"]
    return {"units": "eV per cluster, relative to the C20 cage or the C60 Ih cage",
            "pbe_note": "C20: PBE/def2-TZVP at the PBE/def2-SVP geometry; C60: PBE/def2-SVP single points at the TB geometries",
            "c20_pbe_def2svp": {s: round(dft[f"C20 {s}|PBE/def2-SVP relaxed"]["E"] - dft["C20 cage|PBE/def2-SVP relaxed"]["E"], 3)
                                for s in ("ring", "bowl")},
            "structures": rows, "c20_functionals_def2tzvp": xc,
            "c60_bonds_angstrom": {"tb": [round(v, 3) for v in x["bonds_tb"]],
                                   "xtb": [round(v, 3) for v in x["bonds_xtb"]], "experiment": [1.401, 1.458]},
            "seconds_per_call_c60": {"tb": round(x["sec_per_call_tb"], 4), "xtb": round(x["sec_per_call_xtb"], 3),
                                     "pbe_energy_only_18_threads": round(dft["C60 Ih|PBE/def2-SVP at TB geometry"]["seconds"], 1)}}


def model_smearing():
    """Step 9: random C60 starts relaxed with and without an electronic temperature."""
    d = np.load(ROOT / "model_smearing.npz")
    out = {"c60_energy_eV_per_atom": round(float(d["E_ref"]), 6), "runs": []}
    for kT in np.unique(d["kT"]):
        m = d["kT"] == kT
        dE = d["Eb"][m] - d["E_ref"]
        out["runs"].append({"kT_eV": float(kT), "above_c60_eV_per_atom": dE.round(4).tolist(),
                            "calls": d["calls"][m].tolist(), "line_search_failures": int(d["abnormal"][m].sum()),
                            "three_bonded_atoms": d["z3"][m].tolist()})
    return out


def main():
    multistart = random_multistart()
    exports = {
        "ga_history.json": ga_history(),
        "c60_ref.json": c60_reference(multistart["c60_ref_energy_eV_per_atom"]),
        "relaxation_multistart.json": multistart,
        "searches.json": searches(),
        "gallery.json": gallery(),
        "anneal_path.json": anneal_path(),
        "model_vibrations.json": model_vibrations(),
        "model_levels.json": model_levels(),
        "model_isomers.json": model_isomers(),
        "model_smearing.json": model_smearing(),
    }
    web = ROOT / "web"
    web.mkdir(exist_ok=True)
    for name, payload in exports.items():
        encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n"
        size = (web / name).write_bytes(encoded.encode("utf-8"))
        print(f"web/{name} ({size:,} bytes)")


if __name__ == "__main__":
    main()
