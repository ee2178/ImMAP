#!/usr/bin/env python3
"""
Which parameters of an unrolled net never receive a gradient? Builds each net from a guided-recon
config, runs one forward + backward on a small random problem, and lists the parameters whose
gradient is None or exactly zero, grouped by layer.

    python scripts/dead_param_scan.py <config.json> [<config.json> ...] [--size 64] [--device cpu]

The usual culprit is the end of an unrolled primal-dual net: the steps after the last primal update
(the last dual updates, the last latent update) feed nothing the output reads, so their parameters
-- and the compute -- are dead by construction.
"""

import argparse
import json
import os
import re
import sys
from collections import defaultdict

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from models import build_model                     # noqa: E402
from operators import FFT2D, Mask, Sense           # noqa: E402


STRIP = re.compile(r"^.*?(layers|cascades|blocks|stack)\.\d+\.")


def problem(H, W, C, R, device, guided, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, 1, H, W, dtype=torch.complex64, generator=g)
    s = torch.randn(1, C, H, W, dtype=torch.complex64, generator=g)
    s = s / s.abs().pow(2).sum(1, keepdim=True).sqrt()
    m = torch.zeros(1, 1, 1, W)
    m[..., ::R] = 1
    m[..., W // 2 - 4: W // 2 + 4] = 1
    m = m.expand(1, 1, H, W).contiguous()
    x, s, m = x.to(device), s.to(device), m.to(device)
    E = Mask(m) @ FFT2D() @ Sense(s)
    y = E.forward(x)
    y = y + 0.01 * torch.randn(y.shape, dtype=y.dtype, generator=g).to(device)
    guide = torch.randn(1, 1, H, W, dtype=torch.complex64, generator=g).to(device) if guided else None
    return y, E, guide


def scan(cfg_path, size, device):
    cfg = json.load(open(cfg_path))
    torch.manual_seed(0)
    net = build_model(cfg).to(device)
    guided = bool(cfg.get("data", {}).get("train", {}).get("guide_slices") is not None
                  or "guide" in json.dumps(cfg["model"]).lower())
    y, E, guide = problem(size, size, 4, 4, device, guided=True)
    sigma = torch.full((1, 1, 1, 1), 0.01, device=device)
    try:
        out = net(y, E=E, sigma=sigma, guide=guide)
    except TypeError:
        out = net(y, E=E, sigma=sigma)
    out = out[0] if isinstance(out, (tuple, list)) else out
    (out.abs() ** 2).mean().backward()
    dead = defaultdict(list)
    n_dead = n_all = 0
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        n_all += p.numel()
        if p.grad is None or not torch.any(p.grad != 0):
            m = re.search(r"(?:layers|cascades|blocks|stack)\.(\d+)\.", name)
            dead[m.group(1) if m else "-"].append((name, p.numel(), "none" if p.grad is None else "zero"))
            n_dead += p.numel()
    L = max([int(k) for k in dead if k != "-"] + [-1])
    return dict(cfg=os.path.basename(cfg_path), type=cfg["model"]["type"], n_all=n_all,
                n_dead=n_dead, dead=dict(dead), last_layer=L)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    res = []
    for c in args.configs:
        try:
            r = scan(c, args.size, args.device)
        except Exception as err:                                   # noqa: BLE001
            print(f"\n{os.path.basename(c)}: FAILED {type(err).__name__}: {str(err)[:300]}", flush=True)
            continue
        res.append(r)
        print(f"\n{r['cfg']} ({r['type']}): {r['n_dead']:,} of {r['n_all']:,} parameters dead "
              f"({100 * r['n_dead'] / max(r['n_all'], 1):.2f}%)", flush=True)
        for k in sorted(r["dead"], key=lambda k: (k == "-", int(k) if k != "-" else 0)):
            items = r["dead"][k]
            short = [STRIP.sub("", nm) + f"[{why}]" for nm, _, why in items[:14]]
            print(f"  layer {k}: {sum(n for _, n, _ in items):,} params in {len(items)} tensors: "
                  + ", ".join(short) + (" ..." if len(items) > 14 else ""), flush=True)
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
