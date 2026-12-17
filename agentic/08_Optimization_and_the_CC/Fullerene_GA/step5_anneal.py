"""Step 5: simulated annealing (MD, anneal.py) on C20 and C60, all runs in parallel.

C20: does annealing find the bowl (the lowest C20 isomer) more cheaply than random
     multistart (Step 4)? Cost = energy+force calls, MD steps included.
C60: how close does annealing get to E_ref, and what does it make instead?

Usage (needs step4_results.npz):
    python3 step5_anneal.py run 20                    all four C20 schedules, ~2 min
    python3 step5_anneal.py run 60 10000 30000 100000 C60 without the 300k schedule, ~10 min
    python3 step5_anneal.py plot                      figure, GIF and viewer from both files
Each run writes step5_C{N}.npz; plot writes step5_anneal.png, step5_anneal.gif,
viewer_step5.html. Seeds depend only on (N, schedule, run number), so a schedule run
later gives the same runs as it would have in one big batch.
"""
import parallel  # first: one BLAS thread per process

import sys

import numpy as np
import matplotlib.pyplot as plt

import carbon_tb as tb
import structures as st
import anneal as an
import viz

T0 = 4000.0                      # K, well above where small carbon clusters melt
RUNS = {20: 36, 60: 18}          # independent anneals per schedule
LENGTHS = {20: (2000, 6000, 20000, 60000), 60: (10000, 30000, 100000, 300000)}
RECORD = (60, 100000)            # the MD path of this schedule's first run is kept for the movie


def one_anneal(task):
    N, steps, seed, record = task
    rng = np.random.default_rng(seed)
    radius = 1.25 * N ** (1 / 3)
    R0, _, info0 = st.relax(st.random_cluster(N, rng, radius), fmax=1e-2, maxiter=4000)
    R, Eb, calls, info = an.anneal(R0, T0, steps, rng, R_wall=1.5 * radius,
                                   record_every=record)
    return dict(steps=steps, seed=seed, Eb=Eb, calls=calls + info0["nfev"],
                cls=st.classify(R), R=R, path=info["path"], Tkin=info["Tkin"])


def load_step4():
    s4 = np.load("step4_results.npz", allow_pickle=True)
    k20 = list(s4["sizes"]).index(20)
    return dict(target={20: float(s4["E20"][1]), 60: float(s4["E_ref"])},
                Eb20=s4["Eb"][k20], nfev20=s4["nfev"][k20], Eb60=s4["Eb60"], nfev60=s4["nfev60"])


def table(d):
    """Print one line per schedule: mean calls, best, median, success rate, cost per success."""
    target = float(d["target"])
    print(f"\n===== C{int(d['N'])}, T0 = {T0:.0f} K, success = within 1e-3 eV/atom of"
          f" {target:+.4f} =====")
    print(f"{'MD steps':>9s} {'runs':>5s} {'calls':>8s} {'best':>9s} {'median':>9s}"
          f" {'success':>8s} {'calls/success':>14s}   classes")
    for L in sorted(set(d["steps"])):
        sel = d["steps"] == L
        Eb = d["Eb"][sel]
        ok = Eb < target + 1e-3
        calls = d["calls"][sel].mean()
        per = calls / ok.mean() if ok.any() else np.inf
        names, counts = np.unique(d["cls"][sel], return_counts=True)
        print(f"{L:9d} {sel.sum():5d} {calls:8.0f} {Eb.min():+9.4f} {np.median(Eb):+9.4f}"
              f" {ok.mean():8.1%} {per:14.0f}   {dict(zip(names.tolist(), counts.tolist()))}")
    b = int(np.argmin(d["Eb"]))
    print(f"best run ({d['steps'][b]} MD steps): {d['Eb'][b] - target:+.4f} eV/atom above target;"
          f" {st.classify(d['R'][b])}, {st.describe(d['R'][b])}")


def run(N, lengths):
    s4 = load_step4()
    if N == 20:
        ok = s4["Eb20"] < s4["target"][20] + 1e-3
        print(f"multistart, C20: bowl found by {ok.mean():.1%} of {len(ok)} starts,"
              f" {s4['nfev20'].mean():.0f} calls each")
    tasks = [(N, L, 10**6 * N + 1000 * LENGTHS[N].index(L) + r,
              200 if ((N, L) == RECORD and r == 0) else 0)
             for L in lengths for r in range(RUNS[N])]
    tasks.sort(key=lambda t: -t[1])            # longest first, so the pool stays busy
    out = parallel.run(one_anneal, tasks, f"C{N} annealing", chunksize=1)
    rec = [o for o in out if o["path"]]
    d = dict(T0=T0, N=N, target=s4["target"][N],
             steps=np.array([o["steps"] for o in out]), seed=np.array([o["seed"] for o in out]),
             Eb=np.array([o["Eb"] for o in out]), calls=np.array([o["calls"] for o in out]),
             cls=np.array([o["cls"] for o in out]), R=np.array([o["R"] for o in out]),
             path=np.array(rec[0]["path"] if rec else np.zeros((0, N, 3))),
             Tkin=np.array(rec[0]["Tkin"] if rec else []))
    np.savez(f"step5_C{N}.npz", **d)
    print(f"saved step5_C{N}.npz")
    table(d)


def plot():
    s4 = load_step4()
    d = {N: dict(np.load(f"step5_C{N}.npz")) for N in (20, 60)}
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, N, lab in ((axs[0], 20, "C$_{20}$ bowl"), (axs[1], 60, "C$_{60}$")):
        D = d[N]
        for k, L in enumerate(sorted(set(D["steps"]))):
            sel = D["steps"] == L
            ax.plot(np.full(sel.sum(), D["calls"][sel].mean()), D["Eb"][sel], "o", ms=4,
                    alpha=0.5, color=f"C{k}", label=f"{L} MD steps")
        n = RUNS[N]
        ax.plot(s4[f"nfev{N}"][:n], s4[f"Eb{N}"][:n], "k.", ms=3, alpha=0.5,
                label=f"multistart (first {n} starts, one each)")
        ax.axhline(float(D["target"]), color="C3", ls="--", lw=0.8)
        ax.text(0.02, float(D["target"]), lab, color="C3", va="bottom",
                transform=ax.get_yaxis_transform())
        ax.set_xscale("log")
        ax.set_xlabel("Energy+force calls per run")
        ax.set_ylabel("Final binding energy (eV/atom)")
        ax.set_title(f"C$_{{{N}}}$: annealing from {T0:.0f} K, {RUNS[N]} runs per schedule")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig("step5_anneal.png", dpi=150)
    plt.close(fig)

    D = d[60]
    rec = int(np.flatnonzero((D["steps"] == RECORD[1]) & (D["seed"] % 1000 == 0))[0])
    path = list(D["path"]) + [D["R"][rec]]
    Es = [tb.binding(tb.energy(p), 60) for p in D["path"]] + [float(D["Eb"][rec])]
    viz.movie(path, Es, "step5_anneal.gif", every=max(1, len(path) // 80))
    runs = [(f"C60 anneal {RECORD[1] // 1000}k steps: the MD path", path, Es)]
    for N in (20, 60):
        D = d[N]
        for L in sorted(set(D["steps"])):
            sel = np.flatnonzero(D["steps"] == L)
            b = sel[np.argmin(D["Eb"][sel])]
            runs.append((f"C{N} best of {len(sel)}, {L} MD steps", [D["R"][b]], [float(D["Eb"][b])]))
    viz.viewer(runs, "viewer_step5.html", "snapshot")
    print("saved step5_anneal.png, step5_anneal.gif, viewer_step5.html")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        N = int(sys.argv[2])
        lengths = [int(a) for a in sys.argv[3:]] or list(LENGTHS[N])
        assert all(L in LENGTHS[N] for L in lengths), f"schedules for C{N}: {LENGTHS[N]}"
        run(N, lengths)
    elif sys.argv[1] == "plot":
        plot()
    else:
        sys.exit(__doc__)
