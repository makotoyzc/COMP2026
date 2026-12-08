"""Score the trained transformers (3 seeds) and both baselines at every Delta, once.

Saves data/scores_N15.npz, which check5.py (trained Delta) and check6.py (held-out
Delta) read. Baselines exist only where there are photos. Also draws 10,000 photos
from each model at each Delta and counts blockade violations.
"""
import time
import numpy as np
import torch
from chain import Chain
from model import load_model
from scores import evaluate
import baselines as bl

SEEDS, EPOCHS, NSAMP = [0, 1, 2], 40, 10_000
ph = np.load("data/photos_N15.npz")
ex = np.load("data/exact_N15.npz")
deltas, split, P = ph["deltas"], ph["split"], ex["p"]
ch = Chain(15)
dev = "mps"
t0 = time.time()

SCAL = ["KL", "Fc", "F", "leak", "M2", "E", "S_model"]
VEC = ["n", "G", "sx"]
out = {}


def store(name, k, s):
    for key in SCAL:
        out.setdefault(f"{name}_{key}", np.full(len(deltas), np.nan))[k] = s[key]
    for key in VEC:
        out.setdefault(f"{name}_{key}", np.full((len(deltas), len(s[key])), np.nan))[k] = s[key]


for k, d in enumerate(deltas):
    store("exact", k, evaluate(ch, P[k], P[k], d))
    if split[k] == "train":
        tr, va = ph["train"][k], ph["val"][k]
        store("hist", k, evaluate(ch, bl.histogram(tr, ch.dim, bl.best_alpha(tr, va, ch.dim)), P[k], d))
        store("prod", k, evaluate(ch, bl.product(bl.product_marginals(tr, ch.occ), ch.occ), P[k], d))

gen = torch.Generator(device=dev).manual_seed(7)
viol = np.zeros((len(SEEDS), len(deltas)))
for j, s in enumerate(SEEDS):
    m = load_model(f"data/ckpt/N15_s{s}_ep{EPOCHS}.pt", device=dev)
    for k, d in enumerate(deltas):
        q = np.exp(m.logq(ch.occ, d))
        store(f"seed{s}", k, evaluate(ch, q, P[k], d))
        x = m.sample(d, NSAMP, generator=gen).cpu().numpy()
        viol[j, k] = np.mean(np.any(x[:, 1:] & x[:, :-1], axis=1))
    print(f"seed {s} scored ({time.time() - t0:.0f} s)", flush=True)

np.savez("data/scores_N15.npz", deltas=deltas, split=split, seeds=SEEDS, viol=viol, **out)
print(f"saved data/scores_N15.npz, {time.time() - t0:.0f} s")
