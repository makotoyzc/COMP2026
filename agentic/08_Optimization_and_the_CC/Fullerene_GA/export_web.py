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


def main():
    multistart = random_multistart()
    exports = {
        "ga_history.json": ga_history(),
        "c60_ref.json": c60_reference(multistart["c60_ref_energy_eV_per_atom"]),
        "relaxation_multistart.json": multistart,
        "searches.json": searches(),
        "gallery.json": gallery(),
        "anneal_path.json": anneal_path(),
    }
    web = ROOT / "web"
    web.mkdir(exist_ok=True)
    for name, payload in exports.items():
        encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n"
        size = (web / name).write_bytes(encoded.encode("utf-8"))
        print(f"web/{name} ({size:,} bytes)")


if __name__ == "__main__":
    main()
