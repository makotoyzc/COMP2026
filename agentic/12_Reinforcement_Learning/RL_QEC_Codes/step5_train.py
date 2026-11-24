"""Step 5: train the RL agent.

    python step5_train.py small                 # (a) n=3 Z-only, (b) n=3 depolarizing; 3 seeds x A, B
    python step5_train.py big MODE SEED MINUTES [bonus=1] [log=1e-3]
                                                # (c) one n=5 depolarizing run

Each run saves data/step5_<tag>.npz (learning log, greedy circuit) and data/step5_<tag>.pt.
"""
import sys
import numpy as np
import torch

import agent
import search
from env import CodeEnv

P_ERR = 0.05


def setup(n, eta):
    """Target K* and T_max = 2 x shortest encoder of a best code (from Step 3)."""
    Ktab = search.K_table(n, P_ERR, eta)
    level = np.load(f"data/codes_n{n}.npz")["level"]
    Kstar = Ktab.min()
    best = Ktab <= Kstar * (1 + 1e-6) + 1e-12
    return Kstar, 2 * int(level[best].min())


def run(tag, n, eta, mode, seed, n_updates, minutes, B=256, **opts):
    Kstar, T_max = setup(n, eta)
    gamma = 1.0 if mode == "A" else 0.99
    print(f"=== {tag}: n = {n}, eta = {eta}, reward {mode}, seed {seed}, "
          f"T_max = {T_max}, K* = {Kstar:.5f}", flush=True)
    print(f"    reward options: {opts}", flush=True)
    env = CodeEnv(n, B, T_max, P_ERR, eta, mode=mode, **opts)
    genv = CodeEnv(n, 1, T_max, P_ERR, eta, mode=mode, **opts)
    net, log = agent.train(env, n_updates, seed=seed, gamma=gamma, target=Kstar,
                           greedy_env=genv, log_every=20, time_limit=60 * minutes,
                           save_path=f"data/step5_{tag}.pt")
    K, gates, actions = agent.greedy_run(net, genv)
    np.savez(f"data/step5_{tag}.npz", **{k: v for k, v in log.items() if k != "first_hit"},
             first_hit=-1 if log["first_hit"] is None else log["first_hit"],
             final_actions=actions[0], final_K=K[0], final_gates=gates[0],
             n=n, eta=eta, mode=mode, seed=seed, T_max=T_max, Kstar=Kstar)
    print(f"    greedy: K = {K[0]:.5f} (K* = {Kstar:.5f}) in {gates[0]} gates; "
          f"first hit after {log['first_hit']} evaluations", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(3)
    if sys.argv[1] == "small":
        for part, eta, n_upd in (("a", np.inf, 300), ("b", 0.5, 600)):
            for mode in ("A", "B"):
                for seed in range(3):
                    run(f"n3_{part}_{mode}_s{seed}", 3, eta, mode, seed, n_upd, minutes=3)
    elif sys.argv[1] == "big":
        mode, seed, minutes = sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
        names = {"bonus": "bonus", "log": "log_eps"}
        opts = {names[k]: float(v) for k, v in (a.split("=") for a in sys.argv[5:])}
        extra = "".join(f"_{k}{v:g}" for k, v in opts.items())
        run(f"n5_c_{mode}{extra}_s{seed}", 5, 0.5, mode, seed, 100000, minutes, **opts)
