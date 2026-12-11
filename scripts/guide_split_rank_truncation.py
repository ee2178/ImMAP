#!/usr/bin/env python3
"""
How many latent dimensions does a trained GuideSplit net need? Restrict every layer's K to rank r
and score the run's validation subset, for a ladder of r -- no retraining.

    python scripts/guide_split_rank_truncation.py <run_dir> --ranks 169,140,120,100,81,64,48,32,16

Per layer, K's latent maps are W_t, W_g: C^Ms -> C^M (and the untied adjoints Wh_t, Wh_g:
C^M -> C^Ms). Take the joint map J = [W_t; W_g] (2M x Ms), its right singular vectors V, and the
projector P_r = V_r V_r^H onto its top-r latent directions; then

    W_t <- W_t P_r,  W_g <- W_g P_r,  Wh_t <- P_r Wh_t,  Wh_g <- P_r Wh_g

so K and its adjoint read and write only r latent directions -- the net with Ms = r, carved out of
the trained one. (s itself still has Ms channels and R(s) still acts on all of them; what leaves s
outside the r directions no longer reaches either contrast.) tie_adjoint nets have no Wh: P_r on W
covers both. Scored exactly as training/recon.py validates (scripts/eval_guided_recon.py: the run's
fixed val subset, its mask, noise, online maps; recon x support; metrics on the organ mask when the
run trained with it), from net_bestval.ckpt by default. A second ladder truncates W_t and W_g each
by its OWN top-r subspace instead (--per-map), for comparison.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

from eval_guided_recon import _batched, load_recon_run, measure, reconstruct, val_subset  # noqa: E402
from models.guide_split import AdjointConv1x1                                           # noqa: E402
from training.metrics import compute_metrics                                            # noqa: E402
from training.recon import _unpack                                                      # noqa: E402


def cw(conv):
    return torch.complex(conv.conv_real.weight[:, :, 0, 0].double(),
                         conv.conv_imag.weight[:, :, 0, 0].double())


def set_cw(conv, w):
    conv.conv_real.weight.data.copy_(w.real.float()[:, :, None, None])
    conv.conv_imag.weight.data.copy_(w.imag.float()[:, :, None, None])


def snapshot(net):
    return {n: p.detach().clone() for n, p in net.named_parameters()}


def restore(net, snap):
    with torch.no_grad():
        for n, p in net.named_parameters():
            p.copy_(snap[n])


@torch.no_grad()
def truncate(net, r, per_map=False):
    for layer in net.layers:
        if layer.W_t is None:
            continue
        Wt, Wg = cw(layer.W_t), cw(layer.W_g)             # (M, Ms)
        Ms = Wt.shape[1]
        if r >= Ms:
            continue
        if per_map:
            Ps = []
            for W in (Wt, Wg):
                V = torch.linalg.svd(W, full_matrices=False)[2].conj().T[:, :r]
                Ps.append(V @ V.conj().T)
        else:
            V = torch.linalg.svd(torch.cat([Wt, Wg], 0), full_matrices=False)[2].conj().T[:, :r]
            Ps = [V @ V.conj().T] * 2
        set_cw(layer.W_t, Wt @ Ps[0])
        set_cw(layer.W_g, Wg @ Ps[1])
        for Wh, P in ((layer.Wh_t, Ps[0]), (layer.Wh_g, Ps[1])):
            if Wh is not None and not isinstance(Wh, AdjointConv1x1):
                set_cw(Wh, P @ cw(Wh))                    # Wh: (Ms, M)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--ranks", default="169,150,130,110,90,81,64,48,32,24,16,8")
    ap.add_argument("--ckpt", default="net_bestval.ckpt")
    ap.add_argument("--per-map", action="store_true", help="also the per-map ladder")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/k_rank")
    args = ap.parse_args()

    run = load_recon_run(args.run_dir, ckpt=args.ckpt)
    cfg, net = run["cfg"], run["net"]
    tr = cfg["training"]
    use_mask = bool(tr.get("use_organ_mask", False))
    rng = tr.get("metric_range", 1.0)
    ds = val_subset(cfg)
    Ms = net.layers[0].Ms
    ranks = sorted({min(int(v), Ms) for v in args.ranks.split(",")}, reverse=True)
    print(f"{run['name']}: Ms {Ms}, {len(ds)} val slices, organ mask {use_mask}, range {rng}; "
          f"ranks {ranks}", flush=True)

    meas = []
    for i in range(len(ds)):
        item = ds[i]
        organ = _unpack(_batched(item))[3]
        meas.append((measure(run, item, seed=args.seed + i), organ))

    def score():
        out = {"psnr": [], "ssim": [], "nrmse": []}
        for m, organ in meas:
            x = reconstruct(run, m)
            x = x * m["support"].to(x.dtype)
            mm = compute_metrics(m["gt"].abs(), x.abs(), data_range=rng,
                                 mask=organ.to(x.device) if use_mask else None)
            for k in out:
                out[k].append(float(mm[k]))
        return {k: float(np.mean(v)) for k, v in out.items()}

    snap = snapshot(net)
    res = {"run": run["name"], "Ms": Ms, "joint": [], "per_map": []}
    for mode in (["joint", "per_map"] if args.per_map else ["joint"]):
        for r in ranks:
            restore(net, snap)
            truncate(net, r, per_map=(mode == "per_map"))
            s = score()
            res[mode].append(dict(rank=r, **s))
            print(f"  {mode:8s} r={r:4d}: PSNR {s['psnr']:.3f}  SSIM {s['ssim']:.4f}  "
                  f"NRMSE {s['nrmse']:.4f}", flush=True)
    restore(net, snap)
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"truncation_{run['name']}.json")
    json.dump(res, open(path, "w"), indent=1)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
