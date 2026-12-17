"""Step 8: past brute force. n = 5, 6, 7, depolarizing (p = 0.05), qubits on a line
(CNOT between neighbors only). No answer key here: a code counts as found when K = 0,
and Check 8 tests every found code by brute force (distance 3, kl.distance).

    python step8_scaling.py anneal N SEED T_MAX PROPOSALS   # one annealing seed
    python step8_scaling.py rl N SEED MINUTES T_MAX           # one RL run (reward A + bonus)
    python step8_scaling.py report                            # checks, table, figure

Results: data/step8_anneal_n{N}_s{SEED}.npz, data/step8_rl_n{N}_s{SEED}.npz (+ .pt).
Budget unit as in Steps 4-7: one gate applied = one evaluation; RL training counts.
"""
import glob
import sys
import time
import numpy as np

import kl
import paulis as P
import search

P_ERR, ETA = 0.05, 0.5


def build(n, seq):
    """Gate sequence -> canonical code."""
    gates = P.actions(n, line=True)
    M = P.canonical(P.start_code(n))
    for g in seq:
        M = P.apply_gate(M, gates[g])
    return P.canonical(M)


def prune(n, seq):
    """Drop gates one at a time (last first) while the code stays perfect (K = 0).
    Gives a shorter encoder, not always the shortest."""
    seq = list(seq)
    i = len(seq) - 1
    while i >= 0:
        trial = seq[:i] + seq[i + 1:]
        if kl.score(build(n, trial), P_ERR, ETA) == 0:
            seq = trial
        i -= 1
    return np.array(seq, dtype=int)


def weights(code):
    """Weight distribution of the 2^(n-1) stabilizer group elements: counts of weight 0..n."""
    n = code.shape[-1] // 2
    G = P.group(code)
    wt = (G[:, :n] | G[:, n:]).sum(1)
    return np.bincount(wt, minlength=n + 1)


def anneal(n, seed, T_max, n_props):
    gates = P.actions(n, line=True)
    D, w = kl.error_pairs(n, P_ERR, ETA)
    f = search.prefix_K_direct(n, gates, D, w)
    K0 = kl.score(P.canonical(P.start_code(n)), P_ERR, ETA)
    rng = np.random.default_rng(8000 + 100 * n + seed)
    t0 = time.time()
    hit, trace, best = search.anneal_fn(f, K0, len(gates), T_max, 1, n_props, rng)
    seq = best[0]
    K = kl.score(build(n, seq), P_ERR, ETA)
    out = dict(n=n, seed=seed, T_max=T_max, n_props=n_props, hit=hit[0], trace=trace[:, 0],
               seq=seq, K=K, seconds=time.time() - t0)
    if K == 0:
        out["pruned"] = prune(n, seq)
    np.savez(f"data/step8_anneal_n{n}_s{seed}.npz", **out)
    print(f"anneal n = {n} seed {seed}: K = {K:.2e} after {hit[0]:,.0f} evaluations, "
          f"{len(seq)} gates" + (f", pruned to {len(out['pruned'])}" if K == 0 else "")
          + f", {out['seconds']:.0f} s", flush=True)


def rl(n, seed, minutes, T_max):
    import torch
    import agent
    from env import CodeEnv
    torch.set_num_threads(2)                  # 9 runs x 2 threads = all 18 cores
    env = CodeEnv(n, 256, T_max, P_ERR, ETA, mode="A", bonus=1.0, line=True)
    genv = CodeEnv(n, 1, T_max, P_ERR, ETA, mode="A", bonus=1.0, line=True)
    print(f"=== RL n = {n}, seed {seed}, T_max = {T_max}, {env.n_actions} actions", flush=True)
    net, log = agent.train(env, 1_000_000, seed=seed, target=0.0, greedy_env=genv,
                           log_every=20, time_limit=60 * minutes,
                           save_path=f"data/step8_rl_n{n}_s{seed}.pt")
    K, gates, actions = agent.greedy_run(net, genv)
    seq = actions[0][:gates[0]]
    np.savez(f"data/step8_rl_n{n}_s{seed}.npz",
             **{k: v for k, v in log.items() if k != "first_hit"},
             first_hit=-1 if log["first_hit"] is None else log["first_hit"],
             seq=seq, K=K[0], n=n, seed=seed, T_max=T_max)
    print(f"    greedy: K = {K[0]:.2e} in {gates[0]} gates; first hit after "
          f"{log['first_hit']} evaluations", flush=True)


def learned_at(d):
    """Evaluations after which the greedy policy is perfect at every later log point."""
    ok = d["greedy_K"] == 0
    later_all = np.flip(np.cumprod(np.flip(ok))).astype(bool)
    return d["evals"][np.argmax(later_all)] if later_all.any() else np.inf


def check(n, seq, label):
    """Check 8 on one found code. Returns (passed, line of text)."""
    code = build(n, seq)
    K = kl.score(code, P_ERR, ETA)
    d = kl.distance(code) if K == 0 else 0
    wts = weights(code)
    text = (f"  {label}: K = {K:.1e}, distance {d}, {len(seq)} gates, stabilizer weights "
            + " + ".join(f"{c}×wt{k}" for k, c in enumerate(wts) if c and k))
    return K == 0 and d == 3, text


def report():
    from known_codes import STEANE, FIVE_QUBIT
    print("reference weights: 5-qubit", weights(FIVE_QUBIT), " Steane", weights(STEANE))
    for f in sorted(glob.glob("data/step8_anneal_n*_s*.npz")):
        d = np.load(f)
        n = int(d["n"])
        if float(d["K"]) == 0:
            ok, text = check(n, d["pruned"], f"anneal n={n} s{int(d['seed'])} (pruned)")
        else:
            ok, text = False, f"  anneal n={n} s{int(d['seed'])}: not found, best K = {float(d['K']):.2e}"
        print(("PASS" if ok else "    ") + text + f"  [{float(d['hit']):,.0f} evals]")
    for f in sorted(glob.glob("data/step8_rl_n*_s*.npz")):
        d = np.load(f)
        n = int(d["n"])
        ok, text = check(n, d["seq"], f"RL n={n} s{int(d['seed'])}")
        print(("PASS" if ok else "    ") + text + f"  [first hit {int(d['first_hit']):,}, "
              f"learned {learned_at(d):,.0f} evals]")
    figure()


def collect():
    """Per n: annealing evals to K = 0 and pruned lengths; RL first hit, learned, greedy length."""
    out = {}
    for f in sorted(glob.glob("data/step8_anneal_n*_s*.npz")):
        d = np.load(f)
        r = out.setdefault(int(d["n"]), {k: [] for k in ("ann", "ann_len", "disc", "learn", "rl_len")})
        r["ann"].append(float(d["hit"]))
        if float(d["K"]) == 0:
            r["ann_len"].append(len(d["pruned"]))
    for f in sorted(glob.glob("data/step8_rl_n*_s*.npz")):
        d = np.load(f)
        r = out.setdefault(int(d["n"]), {k: [] for k in ("ann", "ann_len", "disc", "learn", "rl_len")})
        r["disc"].append(np.inf if int(d["first_hit"]) < 0 else float(d["first_hit"]))
        r["learn"].append(learned_at(d))
        if float(d["K"]) == 0:
            r["rl_len"].append(len(d["seq"]))
    return out


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    R = collect()
    ns = sorted(R)
    print("\n  n | annealing found, median evals | RL first hit | RL learned | encoder gates (anneal pruned / RL)")
    for n in ns:
        r = R[n]
        med = lambda v: f"{np.median(v):,.0f}" if len(v) else "-"
        fin = lambda v: f"{np.isfinite(v).sum()}/{len(v)}"
        print(f"  {n} | {fin(r['ann'])}, {med(r['ann'])} | {fin(r['disc'])}, {med(r['disc'])} | "
              f"{fin(r['learn'])}, {med(r['learn'])} | {sorted(r['ann_len'])} / {sorted(r['rl_len'])}")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4))
    rng = np.random.default_rng(0)
    for k, (key, name) in enumerate((("ann", "simulated annealing"), ("disc", "RL, first discovery"),
                                     ("learn", "RL, learned"))):
        x, y, xm, ym = [], [], [], []
        for n in ns:
            v = np.array(R[n][key])
            if len(v) and np.isfinite(v).any():
                f = v[np.isfinite(v)]
                x += list(n + 0.12 * (k - 1) + 0.03 * rng.standard_normal(len(f))); y += list(f)
                xm.append(n + 0.12 * (k - 1)); ym.append(np.median(v))
        a1.plot(x, y, "o", color=f"C{k}", alpha=0.35, ms=4)
        a1.plot(xm, ym, "-s", color=f"C{k}", label=name + " (median)")
    a1.set_yscale("log")
    a1.set_xticks(ns)
    a1.set_xlabel("qubits n (on a line)")
    a1.set_ylabel("evaluations to a perfect code")
    a1.set_title("Cost to reach K = 0, depolarizing")
    a1.legend(fontsize=8)
    for k, (key, name) in enumerate((("ann_len", "annealing, pruned"), ("rl_len", "RL greedy circuit"))):
        x, y = [], []
        for n in ns:
            m = len(R[n][key])
            x += list(n + 0.12 * (2 * k - 1) + 0.03 * rng.standard_normal(m)); y += R[n][key]
        a2.plot(x, y, "o", color=f"C{2 * k}", alpha=0.6, label=name)
    a2.plot([5], [12], "k*", ms=10, label="shortest, n = 5 (lookup table)")
    a2.set_xticks(ns)
    a2.set_xlabel("qubits n (on a line)")
    a2.set_ylabel("gates in the encoder")
    a2.set_title("Encoder length")
    a2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("figures/step8_scaling.png", dpi=150)
    print("wrote figures/step8_scaling.png")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "anneal":
        anneal(*map(int, sys.argv[2:6]))
    elif cmd == "rl":
        rl(int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]))
    elif cmd == "report":
        report()
