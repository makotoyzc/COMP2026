"""Step 9: export what the portfolio page needs into web/.

  python export_web.py model     # weights of the seed-0 models as JSON + test logits
  python export_web.py data      # curves and photo galleries for the page's plots

Weights: one float32 blob, base64, plus a table of (name, shape, offset). The page runs
them with web/rydberg_model.js; web/test_model.mjs checks that the JavaScript logits
match PyTorch's on test photos.
"""
import base64
import json
import sys
import numpy as np
import torch
from chain import Chain
from model import load_model, D_SHIFT, D_SCALE


def export_model(path, out, n_test=20):
    m = load_model(path)
    a = torch.load(path, map_location="cpu")["args"]
    tensors, blobs, off = [], [], 0
    for name, v in m.state_dict().items():
        if name.endswith("att.mask"):
            continue
        arr = v.detach().cpu().numpy().astype("<f4").ravel()
        tensors.append(dict(name=name, shape=list(v.shape), offset=off, size=arr.size))
        blobs.append(arr)
        off += arr.size
    data = base64.b64encode(np.concatenate(blobs).tobytes()).decode()
    meta = dict(N=a["N"], d=a["d"], layers=a["layers"], heads=m.blocks[0].att.h,
                D_SHIFT=D_SHIFT, D_SCALE=D_SCALE, n_params=off, source=path)
    json.dump(dict(meta, tensors=tensors, data=data), open(out, "w"))

    # test photos: allowed strings at a few Delta, logits from PyTorch
    ch = Chain(a["N"])
    rng = np.random.default_rng(0)
    rows = rng.choice(ch.dim, n_test, replace=False)
    tests = []
    for d in [-1.0, 0.0, 0.6, 2.5, 4.5]:
        x = torch.tensor(ch.occ[rows], dtype=torch.long)
        with torch.no_grad():
            z = m.logits(x, torch.full((n_test,), d))
            lp = m.log_prob(x, torch.full((n_test,), d))
        tests += [dict(delta=d, x=ch.occ[r].tolist(), logits=z[i].tolist(), logp=float(lp[i]))
                  for i, r in enumerate(rows)]
    json.dump(tests, open(out.replace(".json", "_test.json"), "w"))
    if a["N"] == 15:                                   # reference for web/test_exact.mjs
        ref = {str(d): dict(E=float(ch.ground(d)[0][0]), p=(ch.ground(d)[1] ** 2).tolist())
               for d in [-1.0, 0.0, 0.6, 2.5, 5.0]}
        json.dump(dict(states=ch.states.tolist(), cases=ref), open("web/exact_N15_test.json", "w"))
    print(f"{out}: {off} parameters, {len(data) / 1e3:.0f} kB base64, {len(tests)} test photos")


def rnd(a, sig=5):
    """Arrays to lists with `sig` significant digits (NaN -> None), to keep the JSON small."""
    a = np.asarray(a, dtype=float)
    out = np.vectorize(lambda v: float(f"{v:.{sig}g}") if np.isfinite(v) else np.nan)(a) if a.size else a
    return json.loads(json.dumps(out.tolist()).replace("NaN", "null"))


def seeds(z, prefix):
    v = np.asarray(z)
    return dict(mean=rnd(v.mean(0)), lo=rnd(v.min(0)), hi=rnd(v.max(0)))


def export_data(outdir="web"):
    import os
    from entangle import S_vN
    ph = np.load("data/photos_N15.npz")
    deltas, split = ph["deltas"], ph["split"]
    ch = Chain(15)

    # trained-Delta scores (Step 5): every method at the 54 photo Delta values
    sc = np.load("data/scores_N15.npz")
    S = ["seed0", "seed1", "seed2"]
    E0 = sc["exact_E"]
    trained = dict(
        delta=rnd(deltas), split=split.tolist(),
        model_KL=seeds([sc[f"{s}_KL"] for s in S], ""), model_F=seeds([sc[f"{s}_F"] for s in S], ""),
        model_Eerr=seeds([np.abs(sc[f"{s}_E"] - E0) / np.abs(E0) for s in S], ""),
        hist_KL=rnd(sc["hist_KL"]), hist_F=rnd(sc["hist_F"]), hist_Eerr=rnd(np.abs(sc["hist_E"] - E0) / np.abs(E0)),
        prod_KL=rnd(sc["prod_KL"]), prod_F=rnd(sc["prod_F"]), prod_Eerr=rnd(np.abs(sc["prod_E"] - E0) / np.abs(E0)),
        viol=rnd(sc["viol"].max(0)))
    json.dump(trained, open(f"{outdir}/trained_N15.json", "w"))

    # held-out window on the fine grid (Step 6) + exact curves for the physics figure
    f6 = np.load("data/step6_fine.npz")
    fine = f6["fine"]
    ex_S, ex_half = [], []
    for d in fine:
        _, psi = ch.ground(d)
        ex_S.append(ch.entropy(psi ** 2))
        ex_half.append(S_vN(ch, psi, 7))
    heldout = dict(
        delta=rnd(fine), exact_M2=rnd(f6["ex_M2"]), exact_S=rnd(ex_S), exact_Shalf=rnd(ex_half),
        model_KL=seeds(f6["m_KL"], ""), model_F=seeds(f6["m_F"], ""), model_M2=seeds(f6["m_M2"], ""),
        prodI_KL=rnd(f6["pi_KL"]), prodI_F=rnd(f6["pi_F"]), histN_KL=rnd(f6["hn_KL"]), histN_F=rnd(f6["hn_F"]),
        window=[0.35, 0.95], points=[-0.5, 2.0, 3.0], outside=[4.05, 5.0],
        trained=rnd(deltas[split == "train"]))
    json.dump(heldout, open(f"{outdir}/heldout_N15.json", "w"))

    # training curves (Step 4)
    logs = [json.load(open(f"data/ckpt/N15_s{s}_log.json")) for s in range(3)]
    keys = ["train", "val", "floor", "kl_train", "kl_window"]
    json.dump({k: [rnd([r[k] for r in lg]) for lg in logs] for k in keys} | dict(epoch=list(range(1, 41))),
              open(f"{outdir}/training_N15.json", "w"))

    # real photos for the lab: 24 training (or validation, if no training photos) per Delta
    real = {f"{d:.2f}": [int(ph["states"][i]) for i in (ph["train"][k] if split[k] == "train" else ph["val"][k])[:24]]
            for k, d in enumerate(deltas)}
    json.dump(real, open(f"{outdir}/photos_N15.json", "w"))

    # optional parts, written once their steps have run
    if os.path.exists("data/step6b_widths.npz"):
        z = np.load("data/step6b_widths.npz")
        out = dict(delta=rnd(z["fine"]), exact_M2=rnd(z["ex_M2"]), gaps=[])
        for g in [0.4, 0.7, 1.1]:
            out["gaps"].append(dict(gap=g, lo=float(z[f"w{g}_lo"]), hi=float(z[f"w{g}_hi"]),
                                    KL=seeds(z[f"w{g}_KL"], ""), F=seeds(z[f"w{g}_F"], ""),
                                    M2=seeds(z[f"w{g}_M2"], ""), prodI_KL=rnd(z[f"w{g}_piKL"])))
        json.dump(out, open(f"{outdir}/widths_N15.json", "w"))
    if os.path.exists("data/scores_N25.npz"):
        z = np.load("data/scores_N25.npz")
        E0 = z["E0"]
        json.dump(dict(delta=rnd(z["deltas"]), split=z["split"].tolist(), unseen=rnd(z["unseen"]),
                       model_KL=seeds(z["m_KL"], ""), model_F=seeds(z["m_F"], ""),
                       model_Eerr=seeds(np.abs(z["m_E"] - E0) / np.abs(E0), ""),
                       hist_KL=rnd(z["hist_KL"]), hist_F=rnd(z["hist_F"]),
                       prod_KL=rnd(z["prod_KL"]), prod_F=rnd(z["prod_F"])),
                  open(f"{outdir}/N25.json", "w"))
    if os.path.exists("data/step8_entanglement.npz"):
        z = np.load("data/step8_entanglement.npz")
        json.dump({f"N{N}": dict(delta=rnd(z[f"N{N}_grid"]), exact=rnd(z[f"N{N}_exact"]), model=seeds(z[f"N{N}_model"], ""))
                   for N in [15, 25]} | dict(prof_delta=float(z["prof_delta"]), prof_exact=rnd(z["prof_exact"]),
                                              prof_model=seeds(z["prof_model"], "")),
                  open(f"{outdir}/entanglement.json", "w"))
    for f in sorted(os.listdir(outdir)):
        print(f"{outdir}/{f}: {os.path.getsize(f'{outdir}/{f}') / 1e3:.0f} kB")


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "model":
        export_model("data/ckpt/N15_s0_ep40.pt", "web/model_N15.json")
        export_model("data/ckpt/N25_s0_ep40.pt", "web/model_N25.json")
    if what == "data":
        export_data()
