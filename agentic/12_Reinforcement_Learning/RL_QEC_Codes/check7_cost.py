"""Check 7.4: one trained noise-aware policy against a separate search for every noise model.

    python check7_cost.py TAG [TAG ...]      # e.g. n4_A_log_eps1e-06_s0_m15

Noise models: the Step 7 test grid at p = 0.05, 29 values of eta from 1e-3 to 1e4.
  annealing   search.anneal (the Step 6 baseline), 10 seeds per eta: evaluations until the
              first code with K <= K* (Step 3's best possible K). Cost per eta = the median.
  policy      its training evaluations (from the saved log), then one greedy circuit per eta
              (at most T_max gates). Quality from its saved test table (data/step7_TAG_test.json):
              how many of the 29 it gets exactly right, and how many within 10 % of K*.
Break-even: the number of noise models at which training once costs the same as searching
each one separately.
"""
import json
import sys
import numpy as np

import search

N, P_ERR, SEEDS, PROPS = 4, 0.05, 10, 4000
ETAS = np.logspace(-3, 4, 29)                      # = step7_noise_aware.TEST_ETA


def annealing_costs(T_max):
    nxt = search.next_table(N)
    rng = np.random.default_rng(74)
    out = []
    for eta in ETAS:
        Ktab = search.K_table(N, P_ERR, eta)
        hit, _ = search.anneal(nxt, Ktab, T_max, SEEDS, PROPS, rng, target=Ktab.min())
        out.append((eta, float(np.median(hit)), int(np.isfinite(hit).sum())))
    return out


def policy(tag):
    log = np.load(f"data/step7_{tag}_log.npz")
    rows = [r for r in json.load(open(f"data/step7_{tag}_test.json")) if r["p"] == P_ERR]
    assert len(rows) == len(ETAS)
    exact = sum(tuple(r["cls"]) in [tuple(b) for b in r["best_cls"]] for r in rows)
    close = sum(r["K"] <= 1.1 * r["Kstar"] for r in rows)
    return int(log["evals"][-1]), int(log["T_max"]), exact, close


if __name__ == "__main__":
    tags = sys.argv[1:]
    T_max = policy(tags[0])[1]
    ann = annealing_costs(T_max)
    per = np.array([c for _, c, _ in ann])
    print(f"annealing, n = {N}, p = {P_ERR}, T_max = {T_max}, {SEEDS} seeds per eta:")
    for eta, c, found in ann:
        print(f"  eta {eta:9.3g}: median {c:9.0f} evaluations to reach K*  ({found}/{SEEDS} seeds found it)")
    ok = np.isfinite(per)
    print(f"  all {len(ETAS)} noise models: {per[ok].sum():,.0f} evaluations"
          f" (mean {per[ok].mean():,.0f} per eta); {(~ok).sum()} eta where the median never reached K*")
    for tag in tags:
        train, T, exact, close = policy(tag)
        print(f"policy {tag}: training {train:,} evaluations, then <= {T} per eta;"
              f" exactly best at {exact}/{len(ETAS)} eta, within 10 % at {close}/{len(ETAS)};"
              f" break-even after {train / per[ok].mean():,.0f} noise models")
