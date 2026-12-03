#!/usr/bin/env python3
"""GuideSplit against LGGS: one knee training step (forward, backward, Adam), each net in the
training setting of its config cell (scripts/make_guided_recon_configs.py).

    python scripts/bench_guide_split.py                       # lggs, guide_split, guide_split_cal
    python scripts/bench_guide_split.py --arms guide_split --Ks 10 20 30
    python scripts/bench_guide_split.py --arms lggs guide_split+ckpt --Ks 30

The operator is a synthetic SENSE one at knee size (15 coils, R 8 equispaced plus a 4% centre),
the same for every arm, so the data term costs each net the same. An out-of-memory step is
recorded with the memory it reached.
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models import build_model, compile_glue                # noqa: E402
from models.components import set_complex_mode              # noqa: E402
from models.mg_lpds import set_planar_state                 # noqa: E402
from operators import FFT2D, Mask, Sense                     # noqa: E402
from scripts import make_guided_recon_configs as gen         # noqa: E402


def cell(name):
    """(model block, training speed flags) of a config cell; "<cell>+ckpt" checkpoints every
    layer (GuideSplitNet / NCSRLPDSNet checkpoint_layers)."""
    ckpt = name.endswith("+ckpt")
    spec = gen.MODELS[name[:-len("+ckpt")] if ckpt else name]
    params = dict(spec["model"]["params"])
    if ckpt:
        params["checkpoint_layers"] = True
    speed = spec.get("speed") or {}
    params.update(speed.get("params") or {})
    if spec.get("acs_cal"):
        params["acs_cal"] = dict(spec["acs_cal"], acs_lines=None, center_frac=0.04)
    return dict(type=spec["model"]["type"], params=params), dict(speed.get("training") or {})


class speed_mode:
    """The cell's training.complex_conv / planar_state / guided_compile, restored after."""

    def __init__(self, flags):
        self.f = flags

    def __enter__(self):
        self.keep = (set_complex_mode(None), compile_glue.set_mode(None))
        set_complex_mode(self.f.get("complex_conv", "gauss"))
        compile_glue.set_mode("inductor" if self.f.get("guided_compile") else None)
        self.keep_ps = set_planar_state(None)
        set_planar_state(bool(self.f.get("planar_state", False)))

    def __exit__(self, *exc):
        set_complex_mode(self.keep[0])
        compile_glue.set_mode(self.keep[1])
        set_planar_state(self.keep_ps)


def operator(H, W, C, R, device, seed=0):
    g = torch.Generator().manual_seed(seed)
    m = torch.zeros(W)
    m[::R] = 1
    c = max(1, round(0.04 * W))
    m[W // 2 - c // 2:W // 2 - c // 2 + c] = 1
    mask = m.view(1, 1, 1, W).expand(1, 1, H, W).clone()
    maps = torch.randn(1, C, H, W, dtype=torch.complex64, generator=g)
    maps = maps / maps.abs().pow(2).sum(1, keepdim=True).sqrt()
    return (Mask(mask.to(device)) @ FFT2D() @ Sense(maps.to(device)))


def time_step(name, K, args, device):
    block, flags = cell(name)
    block["params"]["K"] = K
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    tag = f"{name:16s} K={K:>2} batch={args.batch} {args.H}x{args.W}"
    net = opt = None
    ts = []
    with speed_mode(flags):
        try:
            torch.manual_seed(0)
            net = build_model({"model": block}).to(device)
            n_par = sum(p.numel() for p in net.parameters())
            opt = torch.optim.Adam(net.parameters(), lr=1e-5)
            E = operator(args.H, args.W, args.coils, 8, device)
            x = torch.randn(args.batch, 1, args.H, args.W, dtype=torch.complex64, device=device)
            w = torch.randn_like(x)
            y = E.forward(x)
            for i in range(args.warmup + args.iters):
                torch.cuda.synchronize()
                t = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                out = net(y, guide=w, E=E)
                xh = out[0] if isinstance(out, tuple) else out
                (xh - x).abs().mean().backward()
                opt.step()
                torch.cuda.synchronize()
                if i >= args.warmup:
                    ts.append(time.perf_counter() - t)
        except torch.cuda.OutOfMemoryError:
            mem = torch.cuda.max_memory_allocated() / 2 ** 30
            print(f"[time] {tag}: OUT OF MEMORY (peak {mem:.1f} GB)", flush=True)
            return dict(s=None, gb=mem)
        finally:
            del net, opt
            torch.cuda.empty_cache()
    mem = torch.cuda.max_memory_allocated() / 2 ** 30
    s = sorted(ts)[len(ts) // 2]
    print(f"[time] {tag}: {s:.3f} s / step (median of {len(ts)}), peak {mem:.1f} GB, "
          f"{n_par / 1e6:.2f}M params", flush=True)
    return dict(s=s, gb=mem, params=n_par)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", nargs="+", default=["lggs", "guide_split", "guide_split_cal"])
    ap.add_argument("--Ks", type=int, nargs="+", default=[30])
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--H", type=int, default=640)
    ap.add_argument("--W", type=int, default=368)
    ap.add_argument("--coils", type=int, default=15)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=7)
    ap.add_argument("--out", default=None, help="write the table as JSON here")
    args = ap.parse_args()
    device = torch.device("cuda")
    print(f"[bench] {torch.cuda.get_device_name(0)}, torch {torch.__version__}", flush=True)
    res = {}
    for name in args.arms:
        for K in args.Ks:
            r = time_step(name, K, args, device)
            res[f"{name} K={K}"] = r
            if r["s"] is None:
                break
    base = {K: res.get(f"lggs K={K}", {}).get("s") for K in args.Ks}
    for k, r in res.items():
        K = int(k.split("K=")[1])
        if r["s"] and base.get(K):
            print(f"[ratio] {k:24s} {r['s'] / base[K]:.2f} x LGGS")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
