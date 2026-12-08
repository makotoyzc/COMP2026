"""Step 2: draw photos from the exact p(x | Delta) for N = 15 and save them with the split.

Photos are stored as indices into the basis (chain.states). The exact p is saved for
scoring only; training code must never read it.
"""
import sys
import time
import numpy as np
from chain import Chain

N = int(sys.argv[1]) if len(sys.argv) > 1 else 15
N_TRAIN, N_VAL = 10_000, 2_000          # photos per Delta: training set, validation set
SEED = 13

grid = np.round(np.arange(-1.0, 4.0001, 0.1), 4)          # 51 values
outside = np.array([4.2, 4.5, 5.0])                        # extrapolation, Step 6 only
deltas = np.concatenate([grid, outside])

# Split (decided after Step 1: Delta_c = 0.654 for the infinite chain, the N = 15
# features sit at 0.5-0.65, so the window 0.4-0.9 covers the whole transition)
window = (deltas >= 0.35) & (deltas <= 0.95)
points = np.isin(deltas, [-0.5, 2.0, 3.0])
out = deltas > 4.0001
split = np.where(window, "window", np.where(points, "points", np.where(out, "outside", "train")))

t0 = time.time()
ch = Chain(N)
rng = np.random.default_rng(SEED)
P = np.zeros((len(deltas), ch.dim))
train = np.zeros((len(deltas), N_TRAIN), dtype=np.int32)
val = np.zeros((len(deltas), N_VAL), dtype=np.int32)
for k, d in enumerate(deltas):
    P[k] = ch.p(d)
    P[k] /= P[k].sum()
    train[k] = rng.choice(ch.dim, size=N_TRAIN, p=P[k])
    val[k] = rng.choice(ch.dim, size=N_VAL, p=P[k])

np.savez_compressed(f"data/photos_N{N}.npz", N=N, deltas=deltas, split=split,
                    states=ch.states, train=train, val=val)
np.savez_compressed(f"data/exact_N{N}.npz", N=N, deltas=deltas, states=ch.states, p=P)
for s in ["train", "window", "points", "outside"]:
    print(f"{s:8s}: {list(deltas[split == s])}")
print(f"saved {len(deltas)} Delta values x ({N_TRAIN} + {N_VAL}) photos, {time.time() - t0:.1f} s")
