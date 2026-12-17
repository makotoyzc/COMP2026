"""Verification suite for exported JSON files in web/.

Run:
    ~/anaconda3/bin/python3 web/test_export.py
"""
import json
import math
from pathlib import Path

WEB_DIR = Path(__file__).resolve().parent
MAX_BYTES = 300 * 1024


def load(name):
    path = WEB_DIR / name
    assert path.exists(), f"missing {path}"
    size = path.stat().st_size
    assert size < MAX_BYTES, f"{name} is {size} bytes (limit {MAX_BYTES})"
    with open(path, encoding="utf-8") as f:
        return json.load(f), size


def test_answer_key():
    d, _ = load("answer_key.json")
    by_n = d["by_n"]

    # Step 3 counts from PLAN.md
    assert by_n["3"]["total_codes"] == 315
    assert by_n["4"]["total_codes"] == 11475
    assert by_n["5"]["total_codes"] == 782595

    # Depolarizing perfect counts and best K (PLAN.md Step 3 update)
    assert by_n["3"]["depolarizing_perfect_count"] == 0
    assert by_n["4"]["depolarizing_perfect_count"] == 0
    assert by_n["5"]["depolarizing_perfect_count"] == 2592
    assert math.isclose(by_n["3"]["depolarizing_best_K"], 0.01861, rel_tol=1e-3)
    assert math.isclose(by_n["4"]["depolarizing_best_K"], 0.001667, rel_tol=1e-3)
    assert by_n["5"]["depolarizing_best_K"] == 0.0

    # Perfect 5-qubit codes by encoder length: 10 (60), 11 (552), 12 (1,980)
    assert by_n["5"]["perfect_encoder_length"]["by_length"] == {
        "10": 60,
        "11": 552,
        "12": 1980,
    }
    assert by_n["3"]["z_only_perfect_count"] == 32
    assert by_n["4"]["z_only_perfect_count"] == 2880

    # Histogram & K*(eta) array lengths
    assert len(d["k_hist_bin_edges"]) == 60
    for n in ("3", "4", "5"):
        assert len(by_n[n]["k_hist_fraction"]) == 59
        assert sum(by_n[n]["encoder_length"]["counts"]) == by_n[n]["total_codes"]
    assert len(d["k_star_vs_eta"]["eta"]) == 141
    assert len(d["k_star_vs_eta"]["n3"]) == 141
    assert len(d["k_star_vs_eta"]["n4"]) == 141
    assert d["switch_eta"]["3"] == 0.5
    assert math.isclose(d["switch_eta"]["4"], 0.0126, rel_tol=1e-2)
    print("PASS  answer_key.json")


def test_found_code():
    d, _ = load("found_code.json")
    assert d["n"] == 5
    assert d["k"] == 1
    assert d["K"] == 0.0
    assert d["distance"] == 3

    gens = d["generators"]
    assert len(gens) == 4
    for g in gens:
        assert len(g) == 5
        assert set(g) <= {"I", "X", "Y", "Z"}
    # PLAN.md Step 5 update: first generator is XZZXI
    assert gens[0] == "XZZXI"

    assert d["n_gates"] == 10
    assert d["shortest_encoder_length"] == 10
    assert d["trivial_gates"] == 0
    assert len(d["circuit"]) == 10
    assert d["circuit_labels"] == [
        "H5", "CNOT54", "CNOT52", "H5", "CNOT51",
        "CNOT13", "H1", "CNOT14", "CNOT23", "CNOT51",
    ]
    assert d["stabilizer_weights"] == [0] + [4] * 15
    assert len(d["circuit_trace"]) == 11
    assert d["circuit_trace"][-1]["K"] == 0.0
    assert d["circuit_trace"][-1]["generators"] == gens
    print("PASS  found_code.json")


def test_search_vs_rl():
    d, _ = load("search_vs_rl.json")

    # Step 6 medians for n = 5 (PLAN.md Step 6 update table)
    n5 = {row["id"]: row for row in d["median_table"]["5"]}
    assert n5["random"]["found"] == 10 and n5["random"]["median_evals"] == 40600
    assert n5["annealing"]["found"] == 10 and n5["annealing"]["median_evals"] == 28690
    assert n5["rl_discovery"]["found"] == 10 and n5["rl_discovery"]["median_evals"] == 62586
    assert n5["rl_learned_A_bonus1"]["found"] == 3
    assert math.isclose(n5["rl_learned_A_bonus1"]["median_evals"], 3.2226e6, rel_tol=1e-3)
    assert n5["rl_learned_A_log_eps0.001"]["found"] == 1
    assert math.isclose(n5["rl_learned_A_log_eps0.001"]["median_evals"], 4.5647e6, rel_tol=1e-3)
    assert n5["rl_learned_A"]["found"] == 0 and n5["rl_learned_A"]["median_evals"] is None
    assert n5["rl_learned_B"]["found"] == 0 and n5["rl_learned_B"]["median_evals"] is None

    # Step 6 medians for n = 3 (PLAN.md Step 6 update text)
    n3 = {row["id"]: row for row in d["median_table"]["3"]}
    assert n3["random"]["median_evals"] == 21
    assert n3["annealing"]["median_evals"] == 30
    assert n3["rl_discovery"]["median_evals"] == 663
    assert math.isclose(n3["rl_learned_A"]["median_evals"], 1.0906e5, rel_tol=1e-3)
    assert math.isclose(n3["rl_learned_B"]["median_evals"], 3.0874e5, rel_tol=1e-3)

    # Curves match grid length and are non-decreasing in [0, 1]
    for n in ("3", "5"):
        panel = d["by_n"][n]
        m = len(panel["evals_grid"])
        assert m == 300
        for c in panel["curves"]:
            frac = c["fraction_found"]
            assert len(frac) == m
            assert all(0.0 <= x <= 1.0 for x in frac)
            assert all(frac[i] <= frac[i + 1] + 1e-9 for i in range(m - 1))
    print("PASS  search_vs_rl.json")


def test_learning():
    d, _ = load("learning.json")
    panels = {p["id"]: p for p in d["panels"]}
    assert set(panels) == {"n3_a", "n3_b", "n5_c"}
    assert len(panels["n3_a"]["runs"]) == 6
    assert len(panels["n3_b"]["runs"]) == 6
    assert len(panels["n5_c"]["runs"]) == 6

    # All 3 bonus runs at n = 5 reach K = 0 in 10 gates
    bonus_runs = [r for r in panels["n5_c"]["runs"] if r["variant"] == "A_bonus1"]
    assert len(bonus_runs) == 3
    for r in bonus_runs:
        assert r["final_greedy_K"] == 0.0
        assert r["final_greedy_gates"] == 10
        assert len(r["episodes"]) == len(r["mean_final_K_over_K0"]) == len(r["success_rate"])
        assert r["success_rate"][-1] > 0.9

    # Plain reward A and B got stuck at K/K0 ~ 0.02 (PLAN.md Step 5 update)
    for var in ("A", "B"):
        stuck = [r for r in panels["n5_c"]["runs"] if r["variant"] == var]
        assert len(stuck) == 1
        assert stuck[0]["final_greedy_K"] > 0.001
    print("PASS  learning.json")


def test_noise_aware():
    d, _ = load("noise_aware.json")
    assert len(d["test_eta"]) == 29
    assert d["test_p"] == [0.01, 0.03, 0.05, 0.1]

    # Step 7 n = 4 check numbers from PLAN.md Step 7 update
    n4 = d["by_n"]["4"]
    s4 = n4["summary"]
    assert s4["seen_total"] == 12 and s4["seen_within_10pct"] == 4
    assert s4["unseen_total"] == 104 and s4["unseen_within_10pct"] == 83
    assert s4["seen_exact_best"] == 3 and s4["unseen_exact_best"] == 57

    # Step 7 n = 4 earlier eps=1e-3 run from PLAN.md line 965 (14 / 104 unseen within 10%)
    n4_old = d["variants"]["n4_eps1e-3"]
    assert n4_old["summary"]["unseen_within_10pct"] == 14

    # Both n = 3 and n = 4 have K_agent >= K_star (within float rounding) everywhere
    for key in ("3", "4"):
        entry = d["by_n"][key]
        for p_str, grp in entry["by_p"].items():
            assert len(grp["eta"]) == 29
            assert len(grp["K_star"]) == 29
            assert len(grp["K_agent"]) == 29
            for ka, ks in zip(grp["K_agent"], grp["K_star"]):
                assert ka >= ks * (1 - 1e-4), f"n={key} p={p_str}: K_agent={ka} < K_star={ks}"
    print("PASS  noise_aware.json")


def main():
    test_answer_key()
    test_found_code()
    test_search_vs_rl()
    test_learning()
    test_noise_aware()
    print("\nAll 5 exported JSON checks PASSED.")


if __name__ == "__main__":
    main()
