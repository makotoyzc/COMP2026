"""Does the trained n = 5 agent recover from a move it did not choose?

Force the first move (each of the 30 gates), or the first two moves (every pair), then let
the network play greedily. Count how often it still reaches K = 0 within T_max = 20.
Run for the 3 bonus seeds of Step 5.
    python check8_detour.py
"""
import itertools
import numpy as np
import torch

import agent
from env import CodeEnv

n, T_max, P_ERR, ETA = 5, 20, 0.05, 0.5


def run(net, forced):
    """Greedy play after the forced moves, for a batch of forced sequences (B, k)."""
    B = len(forced)
    env = CodeEnv(n, B, T_max, P_ERR, ETA, mode="A", bonus=1.0)
    obs = env.reset()
    for t in range(forced.shape[1]):
        obs, _, _ = env.step(forced[:, t])
    with torch.no_grad():
        while not env.done.all():
            logits, _ = net(torch.as_tensor(obs))
            obs, _, _ = env.step(logits.argmax(-1).numpy())
    return env.K == 0, env.n_gates


torch.set_num_threads(8)
for seed in range(3):
    env0 = CodeEnv(n, 1, T_max, P_ERR, ETA, mode="A", bonus=1.0)
    net = agent.Net(env0.reset().shape[1], env0.n_actions)
    net.load_state_dict(torch.load(f"data/step5_n5_c_A_bonus1_s{seed}.pt", map_location="cpu"))
    net.eval()
    G = env0.n_actions - 1                                   # gates, without STOP
    one = np.arange(G)[:, None]
    ok1, g1 = run(net, one)
    two = np.array(list(itertools.product(range(G), repeat=2)))
    ok2, g2 = run(net, two)
    # does the forced move change the code at all?
    e = CodeEnv(n, G, T_max, P_ERR, ETA, mode="A", bonus=1.0); e.reset()
    start = e.codes.copy(); e.step(np.arange(G)); changed = (e.codes != start).any((1, 2))
    print(f"seed {seed}: one forced move -> K = 0 in {ok1.sum()}/{G} "
          f"(moves that change the code: {ok1[changed].sum()}/{changed.sum()}, "
          f"that do not: {ok1[~changed].sum()}/{(~changed).sum()}); "
          f"two forced moves -> {ok2.sum()}/{len(two)} ({100 * ok2.mean():.1f} %)", flush=True)

# The same 8 code-changing first moves, but now the network samples its moves (as in training)
print("sampled play after each code-changing first move, 200 games each:")
for seed in range(3):
    env0 = CodeEnv(n, 1, T_max, P_ERR, ETA, mode="A", bonus=1.0)
    net = agent.Net(env0.reset().shape[1], env0.n_actions)
    net.load_state_dict(torch.load(f"data/step5_n5_c_A_bonus1_s{seed}.pt", map_location="cpu"))
    net.eval()
    G = env0.n_actions - 1
    e = CodeEnv(n, G, T_max, P_ERR, ETA, mode="A", bonus=1.0); e.reset()
    start = e.codes.copy(); e.step(np.arange(G)); moves = np.nonzero((e.codes != start).any((1, 2)))[0]
    torch.manual_seed(seed)
    rates = []
    for a in moves:
        env = CodeEnv(n, 200, T_max, P_ERR, ETA, mode="A", bonus=1.0)
        obs = env.reset()
        obs, _, _ = env.step(np.full(200, a))
        with torch.no_grad():
            while not env.done.all():
                logits, _ = net(torch.as_tensor(obs))
                obs, _, _ = env.step(torch.distributions.Categorical(logits=logits).sample().numpy())
        rates.append((env.K == 0).mean())
    labels = [env0.gates[a] for a in moves]
    print(f"seed {seed}: " + ", ".join(f"{g[0]}{''.join(str(q + 1) for q in g[1:])} {100 * r:.0f} %" for g, r in zip(labels, rates)), flush=True)
