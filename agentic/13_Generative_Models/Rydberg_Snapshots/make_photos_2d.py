"""Step 10 (2D): draw photos from the exact p(x | Delta) on the L x L grid (default 5 x 5).

Same Delta grid, photo counts and seed as make_photos.py. The held-out window is moved to
where the checkerboard order sets in on 5 x 5 (smallest gap at Delta = 0, steepest rise of
<M^2> near 0.1, check in check10_grid.py notes): Delta = 0.0 to 0.6, the same width (0.6) as
the chain's window.
"""
import sys
import time
import numpy as np
from grid2d import Grid

L = int(sys.argv[1]) if len(sys.argv) > 1 else 5
N_TRAIN, N_VAL = 10_000, 2_000
SEED = 13
grid = np.round(np.arange(-1.0, 4.0001, 0.1), 4)
outside = np.array([4.2, 4.5, 5.0])
deltas = np.concatenate([grid, outside])
window = (deltas >= -0.05) & (deltas <= 0.65)
points = np.isin(deltas, [-0.5, 2.0, 3.0])
out = deltas > 4.0001
split = np.where(window, "window", np.where(points, "points", np.where(out, "outside", "train")))

t0 = time.time()
g = Grid(L)
rng = np.random.default_rng(SEED)
P = np.zeros((len(deltas), g.dim))
train = np.zeros((len(deltas), N_TRAIN), dtype=np.int32)
val = np.zeros((len(deltas), N_VAL), dtype=np.int32)
for k, d in enumerate(deltas):
    P[k] = g.p(d)
    P[k] /= P[k].sum()
    train[k] = rng.choice(g.dim, size=N_TRAIN, p=P[k])
    val[k] = rng.choice(g.dim, size=N_VAL, p=P[k])
np.savez_compressed(f"data/photos_G{L}.npz", N=L * L, L=L, deltas=deltas, split=split,
                    states=g.states, train=train, val=val)
np.savez_compressed(f"data/exact_G{L}.npz", N=L * L, L=L, deltas=deltas, states=g.states, p=P)
for s in ["train", "window", "points", "outside"]:
    print(f"{s:8s}: {list(deltas[split == s])}")
print(f"saved {len(deltas)} Delta values x ({N_TRAIN} + {N_VAL}) photos, {time.time() - t0:.1f} s")
