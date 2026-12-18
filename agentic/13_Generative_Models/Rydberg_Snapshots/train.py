"""Step 4: maximum-likelihood training of the conditional transformer on the training photos.

Uses only the photos at the training Delta values. The exact p is loaded only to log
scores (exact KL at every Delta); nothing about training or checkpoint choice uses it.
The model kept is the last epoch.

  python train.py --seed 0 --epochs 1          # timing run
  python train.py --seed 0 --epochs 40
  python train.py --grid 5 --seed 0            # Step 10: the 5 x 5 grid (photos_G5.npz)
  python train.py --seed 0 --window 0.5 0.7   # Step 6b: a different held-out window
                                                # (Delta in [lo, hi] dropped, the rest of
                                                # the original window used for training)
"""
import argparse
import json
import math
import time
import numpy as np
import torch
from chain import Chain
from model import PhotoTransformer

ap = argparse.ArgumentParser()
ap.add_argument("--N", type=int, default=15)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--batch", type=int, default=512)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--d", type=int, default=64)
ap.add_argument("--layers", type=int, default=2)
ap.add_argument("--device", default="mps")
ap.add_argument("--tag", default="")
ap.add_argument("--window", type=float, nargs=2, default=None)
ap.add_argument("--kl_every", type=int, default=1)    # exact KL is slow at N = 25
ap.add_argument("--grid", type=int, default=0)        # Step 10: L x L grid instead of a chain
args = ap.parse_args()
if args.grid:
    from grid2d import Grid
    args.N = args.grid ** 2
name = f"G{args.grid}" if args.grid else f"N{args.N}"
tag = args.tag or f"{name}_s{args.seed}"
torch.manual_seed(args.seed)
dev = torch.device(args.device)

ph = np.load(f"data/photos_{name}.npz")
ex = np.load(f"data/exact_{name}.npz")
deltas, split = ph["deltas"], ph["split"]
ch = Grid(args.grid) if args.grid else Chain(args.N)
occ = torch.tensor(ch.occ, dtype=torch.long)
if args.window is not None:                            # Step 6b: move the held-out window
    lo, hi = args.window
    inside = (deltas >= lo - 1e-9) & (deltas <= hi + 1e-9)
    split = np.where(np.isin(split, ["train", "window"]), np.where(inside, "window", "train"), split)
tr_k = np.nonzero(split == "train")[0]
print("training Delta:", list(deltas[tr_k]), "\nheld-out window:", list(deltas[split == "window"]))

# training and validation photos, as (rows of 0/1, Delta)
Xtr = occ[torch.tensor(ph["train"][tr_k].ravel())]
Dtr = torch.tensor(np.repeat(deltas[tr_k], ph["train"].shape[1]), dtype=torch.float32)
Xva = occ[torch.tensor(ph["val"][tr_k].ravel())].to(dev)
Dva = torch.tensor(np.repeat(deltas[tr_k], ph["val"].shape[1]), dtype=torch.float32).to(dev)
Xtr, Dtr = Xtr.to(dev), Dtr.to(dev)

# for scoring: every allowed string at every Delta
P = ex["p"]
S = np.array([ch.entropy(p) for p in P])
allowed = occ.to(dev)


@torch.no_grad()
def logq_allowed(model, delta):
    out = [model.log_prob(allowed[i:i + 32768], torch.full((len(allowed[i:i + 32768]),), float(delta), device=dev))
           for i in range(0, ch.dim, 32768)]
    return torch.cat(out).cpu().double().numpy()


@torch.no_grad()
def exact_kl_all(model):
    out = np.zeros(len(deltas))
    for k, d in enumerate(deltas):
        lq = logq_allowed(model, d)
        m = P[k] > 0
        out[k] = np.sum(P[k][m] * (np.log(P[k][m]) - lq[m]))
    return out


@torch.no_grad()
def val_loss_per_delta(model):
    nll = []
    for i in range(0, len(Xva), 8192):
        nll.append(-model.log_prob(Xva[i:i + 8192], Dva[i:i + 8192]))
    nll = torch.cat(nll).cpu().numpy()
    return nll.reshape(len(tr_k), -1).mean(axis=1)


model = PhotoTransformer(args.N, d=args.d, layers=args.layers).to(dev)
nparam = sum(p.numel() for p in model.parameters())
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
steps_per_epoch = math.ceil(len(Xtr) / args.batch)
total = steps_per_epoch * args.epochs
warm = min(500, total // 10)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
print(f"{tag}: {nparam} parameters, {len(Xtr)} training photos at {len(tr_k)} Delta, "
      f"{steps_per_epoch} steps/epoch, device {dev}")

log = []
kl = np.full(len(deltas), np.nan)
t0 = time.time()
for ep in range(1, args.epochs + 1):
    model.train()
    perm = torch.randperm(len(Xtr), device=dev)
    run, nb = 0.0, 0
    for i in range(0, len(Xtr), args.batch):
        idx = perm[i:i + args.batch]
        loss = -model.log_prob(Xtr[idx], Dtr[idx]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        run += loss.item()
        nb += 1
    model.eval()
    vl = val_loss_per_delta(model)
    if ep % args.kl_every == 0 or ep == args.epochs:
        kl = exact_kl_all(model)
    row = dict(epoch=ep, time=time.time() - t0, train=run / nb, val=float(vl.mean()),
               floor=float(S[tr_k].mean()), kl_train=float(kl[tr_k].mean()),
               kl_window=float(kl[split == "window"].mean()),
               kl_points=float(kl[split == "points"].mean()),
               kl_outside=float(kl[split == "outside"].mean()))
    log.append(row)
    print(f"ep {ep:3d} {row['time']:6.0f}s  train {row['train']:.4f}  val {row['val']:.4f}  "
          f"floor {row['floor']:.4f}  KL train {row['kl_train']:.4f}  "
          f"window {row['kl_window']:.4f}  points {row['kl_points']:.4f}", flush=True)
    if ep % 5 == 0 or ep == args.epochs:
        torch.save(dict(state=model.state_dict(), args=vars(args), epoch=ep),
                   f"data/ckpt/{tag}_ep{ep}.pt")

np.savez(f"data/ckpt/{tag}_final_scores.npz", deltas=deltas, split=split, kl=kl,
         val_loss=vl, S=S, tr_k=tr_k)
json.dump(log, open(f"data/ckpt/{tag}_log.json", "w"), indent=1)
