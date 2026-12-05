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
    """(model block, training speed flags) of a config cell. Suffixes: "+ckpt" checkpoints every
    layer (GuideSplitNet / NCSRLPDSNet checkpoint_layers); "+eager" drops the planar state and
    the compiled glue (the planar complex conv only); "+gdk" rebuilds GuideSplit's gates every dK
    layers (gate_dK), its gate weights tied."""
    base, *opts = name.split("+")
    ckpt, eager, gdk = "ckpt" in opts, "eager" in opts, "gdk" in opts
    spec = gen.MODELS[base]
    params = dict(spec["model"]["params"])
    if ckpt:
        params["checkpoint_layers"] = True
    if gdk:
        params["gate_dK"] = params.get("dK", 5)          # the gates on the adjacency's schedule
    speed = spec.get("speed") or {}
    params.update(speed.get("params") or {})
    if spec.get("acs_cal"):
        params["acs_cal"] = dict(spec["acs_cal"], acs_lines=None, center_frac=0.04)
    flags = dict(speed.get("training") or {})
    if eager:
        flags = dict(complex_conv=flags.get("complex_conv", "planar"))
    return dict(type=spec["model"]["type"], params=params), flags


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
            # a joint cell takes the guide's own k-space (R 4, the same maps) and returns its recon
            joint = bool(block["params"].get("joint"))
            guide = operator(args.H, args.W, args.coils, 4, device).forward(w) if joint else w
            for i in range(args.warmup + args.iters):
                torch.cuda.synchronize()
                t = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                out = net(y, guide=guide, E=E)
                xh = out[0] if isinstance(out, tuple) else out
                loss = (xh - x).abs().mean()
                if joint:
                    loss = loss + (out[1]["guide_recon"] - w).abs().mean()
                loss.backward()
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


def agree(name, K, args, device):
    """The cell fused (its speed flags) vs "+eager" at K layers, the same weights and data: output
    and per-parameter gradient differences. Prints and returns the worst."""
    res = []
    for arm in (name + "+eager", name):
        block, flags = cell(arm)
        block["params"]["K"] = K
        with speed_mode(flags):
            torch.manual_seed(0)
            net = build_model({"model": block}).to(device)
            E = operator(args.H, args.W, args.coils, 8, device)
            g = torch.Generator().manual_seed(1)
            x = torch.randn(1, 1, args.H, args.W, dtype=torch.complex64, generator=g).to(device)
            w = torch.randn(1, 1, args.H, args.W, dtype=torch.complex64, generator=g).to(device)
            out = net(E.forward(x), guide=w, E=E)[0]
            (out - x).abs().mean().backward()
            res.append((out.detach(), {n: p.grad.detach().clone()
                                       for n, p in net.named_parameters() if p.grad is not None}))
            del net
    (o0, g0), (o1, g1) = res
    out_err = float((o0 - o1).abs().max() / o0.abs().max())
    rel = {n: float((g0[n] - g1.get(n, torch.zeros_like(g0[n]))).norm()
                    / (g0[n].norm() + 1e-30)) for n in g0}
    top = sorted(rel.items(), key=lambda kv: -kv[1])[:3]
    med = sorted(rel.values())[len(rel) // 2]
    print(f"[agree] {name} K={K}: output rel err {out_err:.1e}; gradient ||dg||/||g|| median "
          f"{med:.1e}, worst {', '.join(f'{n} {v:.1e}' for n, v in top)}", flush=True)
    return out_err, med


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
    ap.add_argument("--agree", nargs="*", default=[],
                    help="cells to check fused against +eager first (K = --agree-K)")
    ap.add_argument("--agree-K", type=int, default=4)
    ap.add_argument("--no-cudnn-benchmark", action="store_true",
                    help="untuned cuDNN; train.py autotunes (training.cudnn_benchmark, default true), "
                         "and untuned the knee steps run 1.5-2.2x slower (bench_vs_dualcdl.py)")
    args = ap.parse_args()
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = not args.no_cudnn_benchmark
    print(f"[bench] {torch.cuda.get_device_name(0)}, torch {torch.__version__}, cudnn.benchmark "
          f"{torch.backends.cudnn.benchmark}", flush=True)
    for name in args.agree:
        agree(name, args.agree_K, args, device)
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
