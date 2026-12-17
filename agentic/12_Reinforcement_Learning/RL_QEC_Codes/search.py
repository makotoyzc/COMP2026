"""Non-RL baselines on a lookup table of every code (n <= 5), or from the bit rules
(prefix_K_direct, any n, slower; Step 8).

Table: nxt[i, g] = index of the code that gate g turns code i into, built once from the
bit rules and saved to data/next_n{n}.npy. K of every code comes from Step 3's bad pairs.

Budget: one gate applied = one evaluation. A circuit of T gates costs T evaluations,
and its score is the best K over its prefixes (what STOP at the right moment would give).
"""
import os
import time
import numpy as np

import paulis as P
import kl


def load_codes(n):
    d = np.load(f"data/codes_n{n}.npz")
    bad = np.unpackbits(d["bad"], axis=1, count=int(d["n_pairs"])).astype(bool)
    return d["codes"], d["keys"], bad


def next_table(n, chunk=50000):
    path = f"data/next_n{n}.npy"
    if os.path.exists(path):
        return np.load(path)
    codes, keys, _ = load_codes(n)
    order = np.argsort(keys)
    gates = P.actions(n)
    nxt = np.zeros((len(codes), len(gates)), dtype=np.int32)
    t0 = time.time()
    for g, gate in enumerate(gates):
        for s in range(0, len(codes), chunk):
            k = P.key(P.apply_gate(codes[s:s + chunk], gate))
            pos = np.searchsorted(keys, k, sorter=order)
            found = order[pos]
            assert (keys[found] == k).all(), "a gate left the code list"
            nxt[s:s + chunk, g] = found
    print(f"built {path} in {time.time() - t0:.1f} s")
    np.save(path, nxt)
    return nxt


def K_table(n, p=0.05, eta=0.5):
    _, _, bad = load_codes(n)
    _, w = kl.error_pairs(n, p, eta)
    return bad @ w


def replay(nxt, seqs):
    """seqs (B, T) gate indices -> code index after each gate, (B, T)."""
    B, T = seqs.shape
    idx = np.zeros(B, dtype=np.int64)                  # code 0 is the start code
    out = np.zeros((B, T), dtype=np.int64)
    for t in range(T):
        idx = nxt[idx, seqs[:, t]]
        out[:, t] = idx
    return out


def random_search(nxt, Ktab, T_max, n_circuits, rng, batch=100000):
    """Best K (prefix minimum) of each random circuit, in order."""
    best = []
    for s in range(0, n_circuits, batch):
        m = min(batch, n_circuits - s)
        seqs = rng.integers(nxt.shape[1], size=(m, T_max))
        best.append(Ktab[replay(nxt, seqs)].min(1))
    return np.concatenate(best)


def anneal(nxt, Ktab, T_max, n_seeds, n_props, rng, T0=0.3, T1=1e-3, target=0.0):
    """Simulated annealing over gate sequences, all seeds in parallel.

    Energy = (best prefix K) / K_0. One proposal = change one gate = T_max evaluations.
    Returns, per seed, the number of evaluations until the first code with K <= target
    (np.inf if never), and the best energy over time.
    """
    hit, trace, _ = anneal_fn(lambda seqs: Ktab[replay(nxt, seqs)], Ktab[0], nxt.shape[1],
                              T_max, n_seeds, n_props, rng, T0, T1, target)
    return hit, trace


def anneal_fn(prefix_K, K0, n_gates, T_max, n_seeds, n_props, rng, T0=0.3, T1=1e-3,
              target=0.0):
    """The annealing loop. prefix_K(seqs (S, T)) -> K after each gate, (S, T).
    Also returns each seed's best sequence, cut where its best K is first reached."""
    goal = (target * (1 + 1e-6) + 1e-12) / K0
    seqs = rng.integers(n_gates, size=(n_seeds, T_max))
    PK = prefix_K(seqs)
    E = PK.min(1) / K0
    best, best_seq = E.copy(), [s[:np.argmin(k) + 1] for s, k in zip(seqs, PK)]
    hit = np.full(n_seeds, np.inf)
    hit[E <= goal] = T_max
    trace = np.zeros((n_props, n_seeds))
    temps = T0 * (T1 / T0) ** (np.arange(n_props) / max(n_props - 1, 1))
    rows = np.arange(n_seeds)
    for k, T in enumerate(temps):
        new = seqs.copy()
        new[rows, rng.integers(T_max, size=n_seeds)] = rng.integers(n_gates, size=n_seeds)
        PK = prefix_K(new)
        E_new = PK.min(1) / K0
        accept = rng.random(n_seeds) < np.exp(-(E_new - E) / T)
        seqs[accept], E[accept] = new[accept], E_new[accept]
        for i in np.nonzero(accept & (E < best))[0]:
            best_seq[i] = new[i, :np.argmin(PK[i]) + 1]
        best = np.minimum(best, E)
        hit[(best <= goal) & np.isinf(hit)] = (k + 2) * T_max
        trace[k] = best
    return hit, trace, best_seq


def prefix_K_direct(n, gates, D, w, start=None):
    """prefix_K for any n, from the bit rules (no lookup table): Step 8, n = 6 and 7."""
    start = P.canonical(P.start_code(n)) if start is None else start

    def prefix_K(seqs):
        S, T = seqs.shape
        codes = np.repeat(start[None], S, 0)
        out = np.zeros((S, T))
        for t in range(T):
            for g in np.unique(seqs[:, t]):
                idx = seqs[:, t] == g
                codes[idx] = P.apply_gate(codes[idx], gates[g])
            codes = P.canonical(codes)
            out[:, t] = kl.bad_pairs(codes, D).astype(float) @ w
        return out
    return prefix_K
