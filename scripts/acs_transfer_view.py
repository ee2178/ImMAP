#!/usr/bin/env python3
"""What do the ACS-calibrated contrast-transfer nets predict? (scripts/acs_transfer.py, step 1)

Reads the slices acs_transfer.py cached (--cache: the val split) and each run's checkpoint (no
NCSR net, no data loader), and draws, per slice, one row of images and one of |x - target| x 4
inside the anatomy:

    guide        the PD guide as the nets receive it (shown on its own intensity window)
    x_acs        the target through the ACS band
    zero-filled  E^H y
    ratio        a0 w, the ratio-image transfer every net starts from (the first run's sigma/eps)
    <run> aff    the net's local-affine part (a0 + dA) w + dB
    <run>        the net's output x_syn
    target

Under each image: the complex NRMSE inside the anatomy (acs_transfer.py's "nrmse").

--spread n: instead of a random draw, score EVERY val slice with the last run's net and show n of
them evenly spread from its best to its worst (where the transfer stops working). --size: inches
per panel (at --dpi; ~3 keeps the anatomy near its native pixels).

    python scripts/acs_transfer_view.py --cache .../acs_transfer_cache.pt \
        trained_nets/guided_recon/knee/s4_noise-vlow_supp/act_base \
        trained_nets/guided_recon/knee/s4_noise-vlow_supp/act_code --n 6 --out act_view.png
"""
import argparse
import os
import random
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from models.contrast_transfer import build_transfer, local_gain  # noqa: E402


def load_val(path):
    try:
        c = torch.load(path, weights_only=False, mmap=True)
    except (TypeError, RuntimeError):
        c = torch.load(path, weights_only=False)
    return c["val"]


def load_net(run, ckpt, dev, samples=None):
    ck = torch.load(os.path.join(run, ckpt), map_location="cpu", weights_only=False)
    params = dict(ck["params"])
    if samples and params.get("method") == "i2sb":
        params["n_samples"] = int(samples)          # average more reverse runs than in training
    net = build_transfer(params).to(dev).eval()
    net.load_state_dict(ck["model_state_dict"])
    return net, ck


def nrmse(x, gt, om):
    return float(((x - gt).abs().pow(2) * om).sum().sqrt() / (gt.abs().pow(2) * om).sum().sqrt())


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="acs_transfer.py run dirs (act_base, act_code, ...)")
    p.add_argument("--cache", required=True)
    p.add_argument("--ckpt", default="net_bestval.ckpt")
    p.add_argument("--n", type=int, default=6, help="val slices to show")
    p.add_argument("--idx", type=int, nargs="*", default=None, help="val slice indices instead")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="act_view.png")
    p.add_argument("--gain", type=float, default=4.0, help="residual gain")
    p.add_argument("--spread", type=int, default=0,
                   help="n val slices from the last net's best to its worst (scores all of them)")
    p.add_argument("--size", type=float, default=1.9, help="inches per panel (width)")
    p.add_argument("--dpi", type=int, default=100)
    p.add_argument("--sb-samples", type=int, default=None,
                   help="I2SB transfer nets: reverse runs averaged (default: the net's own)")
    a = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val = load_val(a.cache)
    nets = []
    for r in a.runs:
        net, ck = load_net(r, a.ckpt, dev, a.sb_samples)
        name = os.path.basename(os.path.normpath(r))
        nets.append((name, net))
        v = ck.get("val", {})
        print(f"{name}: step {ck.get('step')}, val nrmse {v.get('nrmse', float('nan')):.4f}, "
              f"psnr {v.get('psnr', float('nan')):.2f}  ({net.extra_repr()})", flush=True)

    if a.idx:
        idx = a.idx
    elif a.spread:
        name, net = nets[-1]
        errs = []
        for k in range(len(val)):
            s = {key: t.to(dev) for key, t in val[k].items()}
            with torch.no_grad():
                errs.append(nrmse(net(s["w"], s["xa"], s["wa"], mask=s["om"]), s["gt"],
                                  s["om"].float()))
        order = np.argsort(errs)
        n = min(a.spread, len(val))
        idx = [int(order[round(j * (len(val) - 1) / max(n - 1, 1))]) for j in range(n)]
        q = np.percentile(errs, [0, 10, 50, 90, 100])
        print(f"{name} NRMSE over all {len(val)} val slices: min {q[0]:.3f}  p10 {q[1]:.3f}  "
              f"median {q[2]:.3f}  p90 {q[3]:.3f}  max {q[4]:.3f}; shown (best -> worst): "
              + ", ".join(f"{k} ({errs[k]:.3f})" for k in idx), flush=True)
    else:
        idx = sorted(random.Random(a.seed).sample(range(len(val)), min(a.n, len(val))))

    SHORT = {"affine part": "aff", "one sample": "1 sample"}
    cols = ["guide", "x_acs", "zero-filled", "ratio"]
    for name, net in nets:
        extra = net.part_names[2]
        cols += ([f"{name} {SHORT.get(extra, extra)}"] if extra else []) + [name]
    # the ratio transfer at the first REGRESSION net's sigma / eps (else 2 / 0.01)
    sg = next((float(n_.sigma) for _, n_ in nets if hasattr(n_, "arch")), 2.0)
    ep = next((float(n_.eps) for _, n_ in nets if hasattr(n_, "arch")), 0.01)
    cols.append("target")
    nc, nr = len(cols), 2 * len(idx)
    fig, ax = plt.subplots(nr, nc, figsize=(a.size * nc, a.size * 1.18 * nr), squeeze=False)
    tot = {c: [] for c in cols if c not in ("guide", "target")}
    for i, k in enumerate(idx):
        s = {key: t.to(dev) for key, t in val[k].items()}
        gt, om, w = s["gt"], s["om"].float(), s["w"]
        with torch.no_grad():
            imgs = {"guide": w, "x_acs": s["xa"], "zero-filled": s["zf"]}
            for j, (name, net) in enumerate(nets):
                out, _, extra = net(w, s["xa"], s["wa"], return_parts=True, mask=s["om"])
                if net.part_names[2]:
                    imgs[f"{name} {SHORT.get(net.part_names[2], net.part_names[2])}"] = extra
                imgs[name] = out
            imgs["ratio"] = w * local_gain(s["wa"], s["xa"], sg, ep)
        imgs["target"] = gt
        ys, xs = torch.nonzero(s["om"][0, 0], as_tuple=True)
        H, W = gt.shape[-2:]
        r0, r1 = (int(ys.min()), int(ys.max()) + 1) if len(ys) else (0, H)
        c0, c1 = (int(xs.min()), int(xs.max()) + 1) if len(xs) else (0, W)
        r0, r1, c0, c1 = max(r0 - 6, 0), min(r1 + 6, H), max(c0 - 6, 0), min(c1 + 6, W)
        g = gt[0, 0].abs()[r0:r1, c0:c1]
        vmax = float(torch.quantile(g.flatten().float(), 0.995))
        for j, c in enumerate(cols):
            x = imgs[c][0, 0]
            im = x.abs()[r0:r1, c0:c1]
            if c == "guide":                               # its own window: PD is brighter
                im = im * vmax / max(float(torch.quantile(im.flatten().float(), 0.995)), 1e-12)
            ax[2 * i, j].imshow(np.flipud(im.cpu().numpy()), cmap="gray", vmin=0, vmax=vmax)
            if c not in ("guide", "target"):
                e = nrmse(imgs[c], gt, om)
                tot[c].append(e)
                ax[2 * i, j].set_xlabel(f"{e:.3f}", fontsize=8)
                res = ((x - gt[0, 0]).abs() * om[0, 0])[r0:r1, c0:c1] * a.gain
                ax[2 * i + 1, j].imshow(np.flipud(res.cpu().numpy()), cmap="inferno", vmin=0,
                                        vmax=vmax)
            else:
                ax[2 * i + 1, j].axis("off")
            if i == 0:
                ax[0, j].set_title(c, fontsize=9)
        ax[2 * i, 0].set_ylabel(f"val {k}", fontsize=8)
        ax[2 * i + 1, 0].axis("off")
        ax[2 * i + 1, 1].set_ylabel(f"|x - target| x{a.gain:g}", fontsize=7)
    for axx in ax.flat:
        axx.set_xticks([]), axx.set_yticks([])
    fig.suptitle("ACS-calibrated contrast transfer: val slices (under each: complex NRMSE in the "
                 "anatomy)", fontsize=10)
    fig.tight_layout()
    fig.savefig(a.out, dpi=a.dpi)
    print(f"slices {idx}")
    print("mean NRMSE over the shown slices: "
          + "  ".join(f"{c} {np.mean(v):.3f}" for c, v in tot.items()))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
