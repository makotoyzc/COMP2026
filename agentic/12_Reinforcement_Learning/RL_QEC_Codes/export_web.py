"""Export QEC-RL project results to compact JSON files in web/ for a static portfolio page.

Run from the project directory:
    ~/anaconda3/bin/python3 export_web.py

Writes:
    web/answer_key.json     <- figures/step3_answer_key.png  (check3.py)
    web/found_code.json     <- figures/step5_found_code.png  (step5_report.py)
    web/learning.json       <- figures/step5_learning.png    (step5_report.py)
    web/search_vs_rl.json   <- figures/step6_compare.png     (step6_compare.py)
    web/noise_aware.json    <- figures/step7_noise_aware_*.png (step7_noise_aware.py)
    web/noise_aware_long.json <- figures/step7_n4_A_log_eps1e-06_*_m15.png (the 15-min runs)
    web/cost.json           <- Check 7.4 (check7_cost.py)
    web/scaling.json        <- figures/step8_scaling.png (step8_scaling.py)
"""
import glob
import json
import math
import os
from pathlib import Path

import numpy as np

import kl
import paulis as P
import search
import step6_compare
import step7_noise_aware

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "web"
P_ERR = 0.05


def rsig(x, sig=5):
    """Round float to `sig` significant digits; exact 0 -> 0.0; non-finite -> None."""
    val = float(x)
    if not math.isfinite(val):
        return None
    if val == 0.0:
        return 0.0
    return float(f"{val:.{sig}g}")


def rlist(arr, sig=5):
    return [rsig(x, sig) for x in arr]


def int_or_none(x):
    val = float(x)
    if not math.isfinite(val):
        return None
    if val.is_integer():
        return int(val)
    return rsig(val)


def write_json(name, payload):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")
    size_kb = path.stat().st_size / 1024.0
    print(f"wrote {path.relative_to(ROOT)} ({size_kb:.1f} kB)")
    return path


def reward_label(variant):
    """Match step5_report.py / step6_compare.py legend label formatting."""
    return variant.replace("_bonus", " + bonus ").replace("_log_eps", " + log, ε = ")


# ---- 1. Step 3: answer_key.json ---------------------------------------------

def _scores_f32(bad, n, p, eta):
    _, w = kl.error_pairs(n, p, eta)
    return bad.astype(np.float32) @ w.astype(np.float32)


def _is_min(K, Kmin):
    return K <= Kmin + 1e-6 * max(float(Kmin), 1e-12)


def export_answer_key():
    """Reproduce figures/step3_answer_key.png (check3.py) from data/codes_n{3,4,5}.npz."""
    data = {}
    for n in (3, 4, 5):
        d = np.load(f"data/codes_n{n}.npz")
        bad = np.unpackbits(d["bad"], axis=1, count=int(d["n_pairs"])).astype(bool)
        K_dep = _scores_f32(bad, n, P_ERR, 0.5)
        K_z = _scores_f32(bad, n, P_ERR, np.inf)
        data[n] = {
            "codes": d["codes"],
            "level": d["level"],
            "bad": bad,
            "K_dep": K_dep,
            "K_z": K_z,
        }

    # Panel (a): histogram of K (depolarizing, p = 0.05) using exact bins from check3.py
    max_K = max(float(data[n]["K_dep"].max()) for n in (3, 4, 5))
    bin_edges = np.linspace(0.0, max_K * 1.02, 60)

    by_n = {}
    for n in (3, 4, 5):
        D = data[n]
        K_dep = D["K_dep"]
        K_z = D["K_z"]
        lv = D["level"]
        N = len(K_dep)

        pos = K_dep[K_dep > 0]
        hist_frac, _ = np.histogram(
            pos, bins=bin_edges, weights=np.full(len(pos), 1.0 / N)
        )
        hist_counts, _ = np.histogram(pos, bins=bin_edges)

        zero_mask = K_dep == 0
        z_zero_mask = K_z == 0
        lv_counts = np.bincount(lv)

        entry = {
            "n": n,
            "total_codes": int(N),
            "depolarizing_perfect_count": int(zero_mask.sum()),
            "depolarizing_perfect_fraction": rsig(zero_mask.mean()),
            "depolarizing_best_K": rsig(K_dep.min()),
            "depolarizing_max_K": rsig(K_dep.max()),
            "z_only_perfect_count": int(z_zero_mask.sum()),
            "z_only_shortest_encoder": int(lv[z_zero_mask].min()),
            "k_hist_fraction": rlist(hist_frac),
            "k_hist_counts": [int(c) for c in hist_counts],
            "encoder_length": {
                "gates": list(range(int(lv.max()) + 1)),
                "counts": [int(c) for c in lv_counts],
                "fraction": rlist(lv_counts / N),
                "max_gates": int(lv.max()),
                "mean_gates": rsig(lv.mean()),
            },
        }

        if zero_mask.any():
            lv_p = lv[zero_mask]
            lv_p_counts = np.bincount(lv_p, minlength=int(lv.max()) + 1)
            entry["perfect_encoder_length"] = {
                "gates": list(range(int(lv.max()) + 1)),
                "counts": [int(c) for c in lv_p_counts],
                "fraction": rlist(lv_p_counts / len(lv_p)),
                "by_length": {
                    str(int(k)): int(v)
                    for k, v in zip(*np.unique(lv_p, return_counts=True))
                },
                "min_gates": int(lv_p.min()),
            }
            entry["perfect_distance"] = 3
            entry["perfect_stabilizer_weights"] = [0] + [4] * 15

        by_n[str(n)] = entry

    # Panel (c): K*(eta) vs eta on SCAN = logspace(-3, 4, 141) and switch points at p = 0.05
    scan = np.logspace(-3, 4, 141)
    k_star_vs_eta = {
        "eta": rlist(scan),
        "n3": rlist([_scores_f32(data[3]["bad"], 3, P_ERR, e).min() for e in scan]),
        "n4": rlist([_scores_f32(data[4]["bad"], 4, P_ERR, e).min() for e in scan]),
        "n5": [0.0] * len(scan),
    }

    switch_points = {}
    for n in (3, 4):
        D = data[n]
        sig = kl.code_class(D["bad"], n)
        prev = None
        first_switch = None
        for e in scan:
            K = _scores_f32(D["bad"], n, P_ERR, e)
            best = np.unique(sig[_is_min(K, K.min())], axis=0)
            cur = [tuple(int(v) for v in b) for b in best]
            if cur != prev:
                if prev is not None and len(cur) == 1 and first_switch is None:
                    first_switch = float(e)
                prev = cur
        # Match check3.py line 204: n = 3 has an exact tie at eta = 0.5, then switches
        switch_points[str(n)] = 0.5 if n == 3 else rsig(first_switch)

    payload = {
        "source_figure": "figures/step3_answer_key.png",
        "source_script": "check3.py",
        "p": P_ERR,
        "depolarizing_eta": 0.5,
        "k_hist_bin_edges": rlist(bin_edges),
        "by_n": by_n,
        "k_star_vs_eta": k_star_vs_eta,
        "switch_eta": switch_points,
    }
    write_json("answer_key.json", payload)


# ---- 2. Step 5: found_code.json ---------------------------------------------

def export_found_code():
    """Reproduce figures/step5_found_code.png (step5_report.py) from data/step5_n5_c_A_bonus1_s0.npz."""
    tag = "n5_c_A_bonus1_s0"
    d = np.load(f"data/step5_{tag}.npz")
    n = int(d["n"])
    eta = float(d["eta"])
    mode = str(d["mode"])
    T_max = int(d["T_max"])

    codes, _, _ = search.load_codes(n)
    level = np.load(f"data/codes_n{n}.npz")["level"]
    nxt = search.next_table(n)
    Ktab = search.K_table(n, P_ERR, eta)
    gates_list = P.actions(n)
    n_gates_total = len(gates_list)

    idx, used, trivial = 0, 0, 0
    circuit = []
    trace = [
        {
            "step": 0,
            "gate_label": None,
            "K": rsig(Ktab[0]),
            "generators": [P.to_str(row) for row in codes[0]],
        }
    ]
    for a in d["final_actions"]:
        a = int(a)
        if mode == "A" and a == n_gates_total:
            break
        new = int(nxt[idx, a])
        trivial += int(new == idx)
        idx, used = new, used + 1
        g = gates_list[a]
        if g[0] == "CNOT":
            ctrl, tgt = g[1] + 1, g[2] + 1
            lbl = f"CNOT{ctrl}{tgt}"
            gate_obj = {
                "gate": "CNOT",
                "control": ctrl,
                "target": tgt,
                "qubits": [ctrl, tgt],
                "label": lbl,
            }
        else:
            q = g[1] + 1
            lbl = f"{g[0]}{q}"
            gate_obj = {
                "gate": g[0],
                "qubits": [q],
                "label": lbl,
            }
        circuit.append(gate_obj)
        trace.append(
            {
                "step": used,
                "gate_label": lbl,
                "K": rsig(Ktab[idx]),
                "generators": [P.to_str(row) for row in codes[idx]],
            }
        )
        if Ktab[idx] == 0 or used == T_max:
            break

    assert np.isclose(Ktab[idx], float(d["final_K"])), "table replay mismatch"
    M = codes[idx]
    generators = [P.to_str(row) for row in M]
    dist = kl.distance(M)
    G = P.group(M)
    weights = sorted(((G[:, :n] | G[:, n:]).sum(1)).tolist())

    payload = {
        "source_figure": "figures/step5_found_code.png",
        "source_script": "step5_report.py",
        "source_run": tag,
        "n": n,
        "k": 1,
        "distance": int(dist),
        "K": rsig(Ktab[idx]),
        "p": P_ERR,
        "eta": rsig(eta),
        "generators": generators,
        "stabilizer_weights": [int(w) for w in weights],
        "qubit_indexing": "1-based",
        "n_gates": int(used),
        "shortest_encoder_length": int(level[idx]),
        "trivial_gates": int(trivial),
        "circuit": circuit,
        "circuit_labels": [g["label"] for g in circuit],
        "circuit_trace": trace,
    }
    write_json("found_code.json", payload)


# ---- 3. Step 5: learning.json -----------------------------------------------

def export_learning():
    """Reproduce figures/step5_learning.png (step5_report.py) from data/step5_*.npz."""
    runs = {}
    for f in sorted(glob.glob("data/step5_*.npz")):
        tag = f[len("data/step5_"):-4]
        runs[tag] = dict(np.load(f))

    parts_spec = [
        ("n3_a", "(a) n = 3, Z-only", 3, np.inf),
        ("n3_b", "(b) n = 3, depolarizing", 3, 0.5),
        ("n5_c", "(c) n = 5, depolarizing", 5, 0.5),
    ]

    panels = []
    for pre, title, n, eta in parts_spec:
        K_start = float(search.K_table(n, P_ERR, eta)[0])
        panel_runs = []
        K_star = None
        for tag, d in runs.items():
            if not tag.startswith(pre):
                continue
            variant = tag[len(pre) + 1:tag.rindex("_s")]
            K_star = float(d["Kstar"])
            episodes = ((d["update"] + 1) * 256).astype(int).tolist()
            first_hit = int(d["first_hit"])
            panel_runs.append(
                {
                    "run_id": tag,
                    "variant": variant,
                    "label": f"reward {reward_label(variant)}",
                    "seed": int(d["seed"]),
                    "episodes": episodes,
                    "evals": [int(x) for x in d["evals"]],
                    "mean_final_K_over_K0": rlist(d["mean_final_K"]),
                    "success_rate": rlist(d["success"]),
                    "final_greedy_K": rsig(d["final_K"]),
                    "final_greedy_gates": int(d["final_gates"]),
                    "first_hit_evals": None if first_hit < 0 else first_hit,
                }
            )
        panels.append(
            {
                "id": pre,
                "title": title,
                "n": n,
                "p": P_ERR,
                "eta": None if math.isinf(eta) else rsig(eta),
                "noise": "Z-only" if math.isinf(eta) else "depolarizing",
                "K_start": rsig(K_start),
                "K_star": rsig(K_star),
                "K_star_over_K0": rsig(K_star / K_start),
                "episodes_per_update": 256,
                "runs": panel_runs,
            }
        )

    payload = {
        "source_figure": "figures/step5_learning.png",
        "source_script": "step5_report.py",
        "episodes_per_update": 256,
        "panels": panels,
    }
    write_json("learning.json", payload)


# ---- 4. Step 6: search_vs_rl.json -------------------------------------------

def export_search_vs_rl():
    """Reproduce figures/step6_compare.png (step6_compare.py) and the Step 6 median table."""
    by_n = {}
    median_table = {}

    for n in (3, 5):
        d = np.load(f"data/step6_n{n}.npz")
        L = step6_compare.learned(n)
        K_star = float(d["Kstar"])
        T_max = int(d["T_max"])

        raw_curves = [
            ("random", "random circuits", "search", d["rand"]),
            ("annealing", "simulated annealing", "search", d["ann"]),
            ("rl_discovery", "RL, first discovery (reward A)", "rl_discovery", d["disc"]),
        ]
        for variant, vals in L.items():
            if not vals:
                continue
            arr = np.array(vals, dtype=float)
            plural = "s" if len(vals) > 1 else ""
            lbl = f"RL, learned (reward {reward_label(variant)}, {len(vals)} seed{plural})"
            if np.isinf(arr).all():
                lbl += ": never, in 5 min"
            raw_curves.append((f"rl_learned_{variant}", lbl, "rl_learned", arr))

        finite = np.concatenate([c[3][np.isfinite(c[3])] for c in raw_curves])
        grid = np.logspace(
            np.log10(max(float(finite.min()) / 2.0, 1.0)),
            np.log10(float(finite.max()) * 2.0),
            300,
        )

        curves_out = []
        table_rows = []
        for cid, lbl, kind, vals in raw_curves:
            vals_f = np.asarray(vals, dtype=float)
            frac = [(vals_f <= g).mean() for g in grid]
            n_found = int(np.isfinite(vals_f).sum())
            n_seeds = int(len(vals_f))
            med = int_or_none(np.median(vals_f))
            curves_out.append(
                {
                    "id": cid,
                    "label": lbl,
                    "kind": kind,
                    "n_seeds": n_seeds,
                    "n_found": n_found,
                    "seed_evals": [int_or_none(v) for v in vals_f],
                    "median_evals": med,
                    "fraction_found": rlist(frac),
                }
            )
            table_rows.append(
                {
                    "id": cid,
                    "method": lbl,
                    "found": n_found,
                    "total_seeds": n_seeds,
                    "median_evals": med,
                }
            )

        by_n[str(n)] = {
            "n": n,
            "p": P_ERR,
            "eta": 0.5,
            "K_star": rsig(K_star),
            "T_max": T_max,
            "evals_grid": rlist(grid),
            "curves": curves_out,
        }
        median_table[str(n)] = table_rows

    payload = {
        "source_figure": "figures/step6_compare.png",
        "source_script": "step6_compare.py",
        "budget_unit": "evaluations (gates applied)",
        "p": P_ERR,
        "eta": 0.5,
        "by_n": by_n,
        "median_table": median_table,
    }
    write_json("search_vs_rl.json", payload)


# ---- 5. Step 7: noise_aware.json --------------------------------------------

def _eval_noise_aware(n, tag, figure_path):
    mode = tag.split("_")[1][0]
    T_max = int(np.load(f"data/step7_{tag}_log.npz")["T_max"])
    rows = step7_noise_aware.test(n, mode, tag)

    classes = sorted({c for r in rows for c in [r["cls"]] + r["best_cls"]})
    cls_to_idx = {c: i for i, c in enumerate(classes)}

    def ratio(r):
        if r["Kstar"] > 0:
            return r["K"] / r["Kstar"]
        return 1.0 if r["K"] == 0 else math.inf

    seen = [r for r in rows if r["seen"]]
    unseen = [r for r in rows if not r["seen"]]

    by_p = {}
    for p in step7_noise_aware.TEST_P:
        rs = [r for r in rows if r["p"] == p]
        by_p[str(p)] = {
            "p": p,
            "p_seen": bool(p in step7_noise_aware.TRAIN_P),
            "eta": rlist([r["eta"] for r in rs]),
            "K_star": rlist([r["Kstar"] for r in rs]),
            "K_agent": rlist([r["K"] for r in rs]),
            "seen": [bool(r["seen"]) for r in rs],
            "gates": [int(r["gates"]) for r in rs],
            "agent_class": [list(r["cls"]) for r in rs],
            "agent_class_index": [cls_to_idx[r["cls"]] for r in rs],
            "best_classes": [[list(b) for b in r["best_cls"]] for r in rs],
            "best_class_indices": [[cls_to_idx[b] for b in r["best_cls"]] for r in rs],
            "within_10pct": [bool(ratio(r) <= 1.1) for r in rs],
            "is_exact_best": [bool(r["cls"] in r["best_cls"]) for r in rs],
        }

    return {
        "n": n,
        "model_tag": tag,
        "source_figure": figure_path,
        "T_max": T_max,
        "classes": [list(c) for c in classes],
        "summary": {
            "seen_total": len(seen),
            "seen_within_10pct": int(sum(ratio(r) <= 1.1 for r in seen)),
            "seen_exact_best": int(sum(r["cls"] in r["best_cls"] for r in seen)),
            "unseen_total": len(unseen),
            "unseen_within_10pct": int(sum(ratio(r) <= 1.1 for r in unseen)),
            "unseen_exact_best": int(sum(r["cls"] in r["best_cls"] for r in unseen)),
        },
        "by_p": by_p,
    }


def export_noise_aware():
    """Reproduce figures/step7_noise_aware_*.png (step7_noise_aware.py) from saved Step 7 nets."""
    payload = {
        "source_script": "step7_noise_aware.py",
        "train_eta": rlist(step7_noise_aware.TRAIN_ETA),
        "train_p": list(step7_noise_aware.TRAIN_P),
        "test_eta": rlist(step7_noise_aware.TEST_ETA),
        "test_p": list(step7_noise_aware.TEST_P),
        "class_columns": ["(I,x)", "(I,z)", "(x,x)", "(x,z)", "(z,z)"],
        "by_n": {
            "3": _eval_noise_aware(3, "n3_A", "figures/step7_noise_aware_n3.png"),
            "4": _eval_noise_aware(4, "n4_A_log_eps1e-06", "figures/step7_noise_aware_n4.png"),
        },
        "variants": {
            "n4_eps1e-3": _eval_noise_aware(
                4, "n4_A_log_eps0.001", "figures/step7_noise_aware_n4_eps1e-3.png"
            ),
        },
    }
    write_json("noise_aware.json", payload)


def _class_K(cls, p, eta):
    """K of a code class: bad-pair counts per type times the pair weight of that type."""
    px, _, pz = kl.pauli_probs(p, eta)
    return float(np.dot(cls, [px, pz, px * px, px * pz, pz * pz]))


def _switch_eta(a, b, p, lo=1e-4, hi=1.0):
    """eta where classes a and b have equal K (bisection in log eta)."""
    f = lambda e: _class_K(a, p, e) - _class_K(b, p, e)
    assert f(lo) * f(hi) < 0
    for _ in range(80):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if f(lo) * f(mid) > 0 else (lo, mid)
    return math.sqrt(lo * hi)


def export_noise_aware_long():
    """The six 15-minute Step 7 runs (2026-12-17): one in full, all six as a summary."""
    runs = []
    for f in sorted(glob.glob("data/step7_n4_A_log_eps1e-06_*_m15_test.json")):
        tag = Path(f).name[len("step7_"):-len("_test.json")]
        rows = json.load(open(f))
        log = np.load(f"data/step7_{tag}_log.npz")
        seen = [r for r in rows if r["seen"]]
        unseen = [r for r in rows if not r["seen"]]
        close = lambda rs: int(sum(r["K"] <= 1.1 * r["Kstar"] for r in rs))
        exact = lambda rs: int(sum(r["cls"] in r["best_cls"] for r in rs))
        runs.append({
            "tag": tag, "seed": int(tag.split("_s")[-1].split("_")[0]),
            "x_heavy_half": "_x0.5_" in tag,
            "training_evals": int(log["evals"][-1]),
            "seen_within_10pct": close(seen), "seen_exact_best": exact(seen),
            "unseen_within_10pct": close(unseen), "unseen_exact_best": exact(unseen),
            "seen_total": len(seen), "unseen_total": len(unseen),
            "classes_used": sorted({tuple(r["cls"]) for r in rows}),
            "gates": sorted({int(r["gates"]) for r in rows}),
            "worst_K_over_Kstar": rsig(max(r["K"] / r["Kstar"] for r in rows)),
        })
    main = _eval_noise_aware(4, "n4_A_log_eps1e-06_s0_m15",
                             "figures/step7_n4_A_log_eps1e-06_s0_m15.png")
    d = np.load("data/codes_n4.npz")
    bad = np.unpackbits(d["bad"], axis=1, count=int(d["n_pairs"])).astype(bool)
    cls = kl.code_class(bad, 4)
    info = {}
    for c in main["classes"]:
        sel = (cls == np.array(c)).all(1)
        info[str(tuple(c))] = {"codes": int(sel.sum()), "shortest_encoder": int(d["level"][sel].min())}
    agent, xbest = (0, 0, 2, 4, 0), (0, 1, 1, 4, 0)
    payload = {
        "source": "step7_noise_aware.py 4 A 15 log=1e-6 seed=S [xside=0.5], 2026-12-17",
        "runs": runs,
        "main": main,
        "class_info": info,
        "switch_eta": {str(p): rsig(_switch_eta(agent, xbest, p)) for p in step7_noise_aware.TEST_P},
        "test_eta": rlist(step7_noise_aware.TEST_ETA),
        "train_eta": rlist(step7_noise_aware.TRAIN_ETA),
        "class_columns": ["(I,x)", "(I,z)", "(x,x)", "(x,z)", "(z,z)"],
    }
    write_json("noise_aware_long.json", payload)


def export_cost():
    """Check 7.4: annealing for every noise model vs one trained policy (check7_cost.py)."""
    import check7_cost
    tags = [Path(f).name[len("step7_"):-len("_test.json")]
            for f in sorted(glob.glob("data/step7_n4_A_log_eps1e-06_*_m15_test.json"))]
    T_max = check7_cost.policy(tags[0])[1]
    ann = check7_cost.annealing_costs(T_max)
    per = np.array([c for _, c, _ in ann])
    pol = []
    for tag in tags:
        train, T, exact, close = check7_cost.policy(tag)
        pol.append({"tag": tag, "training_evals": train, "per_noise_model": T,
                    "exact_best": exact, "within_10pct": close,
                    "break_even_noise_models": int(round(train / per.mean()))})
    write_json("cost.json", {
        "source_script": "check7_cost.py", "n": check7_cost.N, "p": check7_cost.P_ERR,
        "seeds_per_eta": check7_cost.SEEDS, "T_max": T_max,
        "eta": rlist([e for e, _, _ in ann]),
        "anneal_median_evals": [float(c) for c in per],
        "anneal_found": [f for _, _, f in ann],
        "anneal_total_evals": float(per.sum()),
        "policies": pol,
    })


def export_scaling():
    """Step 8: n = 5, 6, 7 on a line (step8_scaling.py)."""
    import step8_scaling as S8
    from known_codes import STEANE

    def describe(n, seq):
        C = S8.build(n, seq)
        G = P.group(C)
        wt = (G[:, :n] | G[:, n:]).sum(1)
        spare = sorted({int(np.nonzero(g[:n] | g[n:])[0][0]) for g in G[wt == 1]})
        keep = [q for q in range(n) if q not in spare]
        rest = G[~(G[:, spare] | G[:, [n + q for q in spare]]).any(1)] if spare else G
        rest = rest[:, keep + [n + q for q in keep]]
        m = len(keep)
        rw = np.bincount((rest[:, :m] | rest[:, m:]).sum(1), minlength=m + 1).tolist()
        kind = ("5-qubit code" if n == 5 else
                "5-qubit code + spare qubits" if m == 5 and rw == [1, 0, 0, 0, 15, 0] and len(spare) == n - 5
                else "other degenerate code")
        gates = P.actions(n, line=True)
        return {"K": float(kl.score(C, P_ERR, 0.5)), "distance": kl.distance(C),
                "weights": S8.weights(C).tolist(), "kind": kind,
                "spare_qubits": [q + 1 for q in spare],
                "generators": [P.to_str(g) for g in C],
                "circuit": [g[0] + "".join(str(q + 1) for q in g[1:]) for g in (gates[a] for a in seq)]}

    runs = []
    for pre, method in (("step8_anneal", "annealing"), ("step8_rl", "rl"), ("step8_scout40", "annealing, T_max 40")):
        for f in sorted(glob.glob(f"data/{pre}_n*_s*.npz")):
            d = np.load(f)
            n = int(d["n"])
            row = {"method": method, "n": n, "seed": int(d["seed"]), "T_max": int(d["T_max"])}
            if method == "rl":
                row.update(first_hit=int(d["first_hit"]), learned=float(S8.learned_at(d)),
                           training_evals=int(d["evals"][-1]),
                           **describe(n, d["seq"]))
            else:
                row.update(evals=float(d["hit"]), **describe(n, d["pruned"]))
            runs.append(row)
    write_json("scaling.json", {
        "source_script": "step8_scaling.py", "p": P_ERR, "eta": 0.5,
        "gate_set": "H, S on every qubit; CNOT between neighbors on a line (both directions)",
        "shortest_n5_line": 12, "shortest_n5_all_gates": 10,
        "steane_weights": S8.weights(STEANE).tolist(),
        "steane_generators": [P.to_str(g) for g in STEANE],
        "runs": runs,
    })


# ---- 9. the trained n = 5 agent, for the live policy figure ---------------------

def export_policy():
    """data/step5_n5_c_A_bonus1_s0.pt -> web/policy_n5.json: the network's weights (float32,
    base64, little-endian) and one greedy game with its logits, so the page can check its own
    forward pass against PyTorch."""
    import base64
    import torch
    import agent
    from env import CodeEnv
    tag, n, eta, T_max = "n5_c_A_bonus1_s0", 5, 0.5, 20
    env = CodeEnv(n, 1, T_max, P_ERR, eta, mode="A", bonus=1.0)
    sd = torch.load(f"data/step5_{tag}.pt", map_location="cpu")
    net = agent.Net(env.reset().shape[1], env.n_actions)
    net.load_state_dict(sd)
    net.eval()
    layers = []
    for name in ("body.0", "body.2", "pi", "v"):
        W = sd[f"{name}.weight"].numpy().astype("<f4")
        b = sd[f"{name}.bias"].numpy().astype("<f4")
        layers.append({"name": name, "shape": list(W.shape),
                       "W": base64.b64encode(W.tobytes()).decode(),
                       "b": base64.b64encode(b.tobytes()).decode()})
    gates = P.actions(n)
    labels = [f"{g[0]}{g[1] + 1}" if g[0] != "CNOT" else f"CNOT{g[1] + 1}{g[2] + 1}" for g in gates] + ["STOP"]
    obs = env.reset()
    steps = []
    with torch.no_grad():
        while not env.done.all():
            logits, v = net(torch.as_tensor(obs))
            a = int(logits.argmax(-1)[0])
            steps.append({"obs": "".join(str(int(x)) for x in obs[0][:-1]), "steps_left": float(obs[0][-1]),
                          "logits": rlist(logits[0].numpy(), 6), "value": rsig(float(v[0]), 6), "action": labels[a],
                          "K_before": rsig(float(env.K[0]), 6)})
            obs, _, _ = env.step(np.array([a]))
    write_json("policy_n5.json", {
        "source": f"data/step5_{tag}.pt", "n": n, "T_max": T_max, "p": P_ERR, "eta": eta,
        "obs": "canonical code bits, row by row (x bits then z bits), then steps left / T_max",
        "actions": labels, "layers": layers, "greedy": steps, "final_K": rsig(float(env.K[0]), 6),
    })


def main():
    os.chdir(ROOT)
    export_answer_key()
    export_found_code()
    export_learning()
    export_search_vs_rl()
    export_noise_aware()
    export_noise_aware_long()
    export_cost()
    export_scaling()
    export_policy()


if __name__ == "__main__":
    main()
