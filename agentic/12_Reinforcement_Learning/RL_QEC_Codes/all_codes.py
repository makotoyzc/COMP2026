"""Every [[n,1]] stabilizer code (signs dropped), by breadth-first search over gates.

Start from the "do nothing" code; each level applies every gate to every code found in
the previous level and keeps the ones never seen before. The level where a code first
appears is its shortest encoder length; (parent, gate) gives a shortest circuit.

Also stores, for every code, which error pairs are bad (logical operators). That does
not depend on the noise, so K at any (p, eta) is one matrix product later.

Run: python all_codes.py 4      -> data/codes_n4.npz
"""
import sys
import time
import numpy as np

import paulis as P
import kl


def bfs(n):
    gates = P.actions(n)
    start = P.canonical(P.start_code(n))[None]
    codes, keys = [start], [P.pack(start)]
    parent, gate, level = [np.array([-1])], [np.array([-1])], [np.array([0])]
    seen = keys[0].copy()                      # sorted keys of every code so far
    frontier, frontier_idx = start, np.array([0])
    total, L = 1, 0
    while len(frontier):
        L += 1
        t0 = time.time()
        new_C, new_k, new_par, new_g = [], [], [], []
        level_keys = np.zeros(0, dtype=np.uint64)
        for gi, g in enumerate(gates):
            C = P.canonical(P.apply_gate(frontier, g))
            k = P.pack(C)
            k, first = np.unique(k, return_index=True)
            fresh = ~np.isin(k, seen) & ~np.isin(k, level_keys)
            idx = first[fresh]
            new_C.append(C[idx]); new_k.append(k[fresh])
            new_par.append(frontier_idx[idx]); new_g.append(np.full(len(idx), gi))
            level_keys = np.concatenate([level_keys, k[fresh]])
        frontier = np.concatenate(new_C)
        k = np.concatenate(new_k)
        frontier_idx = total + np.arange(len(k))
        total += len(k)
        codes.append(frontier); keys.append(k)
        parent.append(np.concatenate(new_par)); gate.append(np.concatenate(new_g))
        level.append(np.full(len(k), L))
        seen = np.sort(np.concatenate([seen, k]))
        print(f"  level {L:2d}: {len(k):8d} new, {total:8d} total, {time.time() - t0:5.1f} s",
              flush=True)
    return (np.concatenate(codes), np.concatenate(keys), np.concatenate(parent),
            np.concatenate(gate), np.concatenate(level))


def all_bad_pairs(codes, chunk=5000):
    n = codes.shape[-1] // 2
    D, _ = kl.error_pairs(n, 0.05, 0.5)        # pair products; weights not needed here
    out = np.zeros((len(codes), len(D)), dtype=bool)
    for s in range(0, len(codes), chunk):
        out[s:s + chunk] = kl.bad_pairs(codes[s:s + chunk], D)
    return out


if __name__ == "__main__":
    n = int(sys.argv[1])
    t0 = time.time()
    print(f"n = {n}: BFS")
    codes, keys, parent, gate, level = bfs(n)
    t1 = time.time()
    print(f"BFS done: {len(codes)} codes in {t1 - t0:.1f} s; bad pairs ...", flush=True)
    bad = all_bad_pairs(codes)
    print(f"bad pairs done in {time.time() - t1:.1f} s")
    np.savez_compressed(f"data/codes_n{n}.npz", codes=codes, keys=keys, parent=parent,
                        gate=gate, level=level, bad=np.packbits(bad, axis=1),
                        n_pairs=bad.shape[1])
    print(f"wrote data/codes_n{n}.npz, total {time.time() - t0:.1f} s")
