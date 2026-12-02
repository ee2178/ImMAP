#!/usr/bin/env python3
"""NCSR-LPDS on the GPU: are the fused paths right, how close are they, and how fast is a step?

    python scripts/bench_ncsr.py                                  # check, agree, time (K = 30)
    python scripts/bench_ncsr.py --Ks 5 10 20 30                  # depth ladder: where it OOMs
    python scripts/bench_ncsr.py --arms 2real complex+ckpt --Ks 30

ARMS -- the same net and weights, run five ways:

    roll           the torch roll path (reference; slow)
    2real          fused, the window applies as two real passes on [re | im] copies in
                   <= 128-channel chunks (the fused path before 2026-12-01)
    complex        fused, one complex pass per apply reading G and x in place
                   (circulant_window.complex_window_apply; ncsr_lpds.COMPLEX_KERNEL)
    2real+ckpt,    the same with every layer checkpointed (NCSRLPDSNet(checkpoint_layers=True):
    complex+ckpt   recomputed in the backward)
    complex+compile  complex with the glue between kernels and convs compiled (inductor;
                   ncsr_lpds.py COMPILED GLUE) and the planar complex conv -- the training
                   setting of the ncsr_lpds cell (NCSR_SPEED_TRAINING)

1. CHECK (small grid, 3 layers): every fused arm against roll -- output and every gradient.
   Stops without timing on a mismatch: a kernel or layout bug; send the log.
2. AGREE (knee size, --agree-K layers): complex vs 2real and complex+ckpt vs complex, output and
   per-parameter gradient differences -- what the new kernel and the checkpointing change
   numerically (float32 summation order; nothing for the checkpointing).
3. TIME: one training step (forward, backward, Adam) per arm and depth. An out-of-memory step is
   RECORDED with the memory reached, and that arm's deeper K's are skipped.
"""
import argparse
import json
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import models.ncsr_lpds as m                     # noqa: E402
from models import compile_glue                  # noqa: E402
from models.components import set_complex_mode   # noqa: E402
from scripts.make_guided_recon_configs import NCSR_LPDS_PARAMS  # noqa: E402

ARMS = {
    "roll": dict(fused=False, complex=True, ckpt=False),
    "2real": dict(fused=True, complex=False, ckpt=False),
    "complex": dict(fused=True, complex=True, ckpt=False),
    "2real+ckpt": dict(fused=True, complex=False, ckpt=True),
    "complex+ckpt": dict(fused=True, complex=True, ckpt=True),
    "complex+compile": dict(fused=True, complex=True, ckpt=False, compile=True),
}


class arm_mode:
    """Set the module switches an arm needs; restore them after."""

    def __init__(self, name):
        self.a = ARMS[name]

    def __enter__(self):
        self.keep = (m.FUSED, m.COMPLEX_KERNEL)
        m.FUSED, m.COMPLEX_KERNEL = self.a["fused"], self.a["complex"]
        on = bool(self.a.get("compile"))
        self.keep_glue = compile_glue.set_mode("inductor" if on else None)
        self.keep_conv = set_complex_mode(None)
        set_complex_mode("planar" if on else "gauss")
        return self.a

    def __exit__(self, *exc):
        m.FUSED, m.COMPLEX_KERNEL = self.keep
        compile_glue.set_mode(self.keep_glue)
        set_complex_mode(self.keep_conv)


def build(params, device, ckpt, seed=0):
    torch.manual_seed(seed)
    return m.NCSRLPDSNet(**dict(params, checkpoint_layers=ckpt)).to(device)


def run_once(name, params, y, w, device):
    """(output, {param: grad}) of one forward + backward of arm `name`."""
    with arm_mode(name) as a:
        net = build(params, device, a["ckpt"])
        x, _ = net(y, guide=w)
        x.abs().pow(2).sum().backward()
        out = (x.detach(), {n: q.grad.detach().clone() for n, q in net.named_parameters()
                            if q.grad is not None})
    del net
    return out


def diff(a, b):
    """(output rel err, median and worst per-parameter ||dg|| / ||g||, worst max-rel,
    worst ||dg|| / (1e-3 ||g|| + 1e-6 max ||g||) -- the CHECK's criterion, <= 1 to pass: a
    gradient many orders below the largest (a last layer's theta) is float32 noise in any
    relative measure)."""
    (x0, g0), (x1, g1) = a, b
    out = float((x0 - x1).abs().max() / x0.abs().max())
    nr = [float((g0[n] - g1[n]).norm() / (g0[n].norm() + 1e-30)) for n in g0]
    mr = [float((g0[n] - g1[n]).abs().max() / (g0[n].abs().max() + 1e-30)) for n in g0]
    top = max(float(g.norm()) for g in g0.values())
    crit = max(float((g0[n] - g1[n]).norm()) / (1e-3 * float(g0[n].norm()) + 1e-6 * top)
               for n in g0)
    return out, statistics.median(nr), max(nr), max(mr), crit


def check(device):
    p = dict(NCSR_LPDS_PARAMS, K=3, M=24, Mh=8, spectral_init=False)
    if p.get("value_channels"):
        p["value_channels"] = 8                          # a bottleneck that fits M = 24
    g = torch.Generator(device="cpu").manual_seed(1)
    y = torch.randn(2, 1, 64, 72, dtype=torch.complex64, generator=g).to(device)
    w = torch.randn(2, 1, 64, 72, dtype=torch.complex64, generator=g).to(device)
    ref = run_once("roll", p, y, w, device)
    ok = True
    for name in ("2real", "complex", "complex+ckpt", "complex+compile"):
        o, gmed, gw, gmax, crit = diff(ref, run_once(name, p, y, w, device))
        good = o < 1e-4 and crit <= 1.0
        ok &= good
        print(f"[check] {name:15s} vs roll: output rel err {o:.2e}, grad ||dg||/||g|| median "
              f"{gmed:.1e} worst {gw:.1e}, worst max-rel {gmax:.1e}, criterion {crit:.2f} -> "
              f"{'OK' if good else 'MISMATCH'}", flush=True)
    return ok


def agree(args, device):
    p = dict(NCSR_LPDS_PARAMS, K=args.agree_K, spectral_init=False)
    g = torch.Generator(device="cpu").manual_seed(2)
    y = torch.randn(1, 1, args.H, args.W, dtype=torch.complex64, generator=g).to(device)
    w = torch.randn(1, 1, args.H, args.W, dtype=torch.complex64, generator=g).to(device)
    res = {n: run_once(n, p, y, w, device)
           for n in ("2real", "complex", "complex+ckpt", "complex+compile")}
    # the noise floor: the same arm twice (any run-to-run nondeterminism, e.g. cuDNN backward)
    res["complex (again)"] = run_once("complex", p, y, w, device)
    rows = {}
    print(f"\n[agree] knee size {args.H}x{args.W}, K={p['K']}: output rel err | per-parameter "
          f"gradient ||dg||/||g|| median, worst | worst max-rel")
    for a, b in (("complex", "complex (again)"), ("2real", "complex"),
                 ("complex", "complex+ckpt"), ("complex", "complex+compile")):
        d = diff(res[a], res[b])[:4]
        rows[f"{b} vs {a}"] = dict(output=d[0], grad_median=d[1], grad_worst=d[2],
                                   grad_maxrel_worst=d[3])
        print(f"[agree]   {b + ' vs ' + a:38s} {d[0]:9.1e} | {d[1]:9.1e} {d[2]:9.1e} | "
              f"{d[3]:9.1e}", flush=True)
    del res
    torch.cuda.empty_cache()
    return rows


def time_step(name, args, device, K):
    """-> (median s / step, peak GB); s is None if the step ran out of memory."""
    p = dict(NCSR_LPDS_PARAMS, spectral_init=False, K=K)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    tag = f"{name:15s} K={K:>2} batch={args.batch} image {args.H}x{args.W}"
    ts, net, opt = [], None, None
    with arm_mode(name) as a:
        try:
            net = build(p, device, a["ckpt"])
            opt = torch.optim.Adam(net.parameters(), lr=1e-5)
            y = torch.randn(args.batch, 1, args.H, args.W, dtype=torch.complex64, device=device)
            w = torch.randn_like(y)
            for i in range(args.warmup + args.iters):
                torch.cuda.synchronize()
                t = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                x, _ = net(y, guide=w)
                x.abs().mean().backward()
                opt.step()
                torch.cuda.synchronize()
                if i >= args.warmup:
                    ts.append(time.perf_counter() - t)
        except torch.cuda.OutOfMemoryError:
            mem = torch.cuda.max_memory_allocated() / 2 ** 30
            print(f"[time] {tag}: OUT OF MEMORY (peak {mem:.1f} GB of "
                  f"{torch.cuda.get_device_properties(0).total_memory / 2 ** 30:.0f})", flush=True)
            return None, mem
        finally:
            del net, opt
            torch.cuda.empty_cache()
    mem = torch.cuda.max_memory_allocated() / 2 ** 30
    s = sorted(ts)[len(ts) // 2]
    print(f"[time] {tag}: {s:.3f} s / step (median of {len(ts)}), peak {mem:.1f} GB", flush=True)
    return s, mem


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", nargs="+", default=["2real", "complex", "complex+ckpt",
                                                  "complex+compile"], choices=list(ARMS))
    ap.add_argument("--K", type=int, default=None, help="layers (default: the cell's)")
    ap.add_argument("--Ks", type=int, nargs="+", default=None,
                    help="a depth ladder instead of --K, ascending")
    ap.add_argument("--agree-K", type=int, default=5, help="layers for the AGREE stage")
    ap.add_argument("--no-agree", action="store_true")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--H", type=int, default=640, help="image grid (knee: 640 x 368)")
    ap.add_argument("--W", type=int, default=368)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--no-roll", action="store_true",
                    help="(kept for old launch lines; roll is timed only when in --arms)")
    ap.add_argument("--override", default=None,
                    help="JSON merged into the cell's params, e.g. "
                         "'{\"value_channels\": null, \"shared_guide_conv\": false}'")
    ap.add_argument("--fp32", action="store_true",
                    help="no TF32 anywhere (cuDNN convs, cuBLAS matmuls): models/groupcdl.py "
                         "sets float32 matmul precision 'high' at import, so by default the "
                         "value maps' einsums and the convs round to TF32 (~1e-3)")
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.fp32:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if a.override:
        NCSR_LPDS_PARAMS.update(json.loads(a.override))
    print(f"[bench] TF32: matmul {torch.backends.cuda.matmul.allow_tf32} "
          f"(precision {torch.get_float32_matmul_precision()}), cudnn "
          f"{torch.backends.cudnn.allow_tf32}", flush=True)
    print(f"[bench] params: value_channels={NCSR_LPDS_PARAMS.get('value_channels')} "
          f"shared_guide_conv={NCSR_LPDS_PARAMS.get('shared_guide_conv')} "
          f"K={NCSR_LPDS_PARAMS['K']}", flush=True)
    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(0)
    print(f"[bench] {props.name} ({props.total_memory / 2 ** 30:.0f} GB) | torch "
          f"{torch.__version__} | triton: {m.cw.HAVE_TRITON}", flush=True)
    if not check(device):
        sys.exit(1)
    agreement = None if a.no_agree else agree(a, device)
    Ks = a.Ks or [a.K or NCSR_LPDS_PARAMS["K"]]
    rows = []
    for name in a.arms:
        for K in Ks:
            s, mem = time_step(name, a, device, K)
            rows.append({"arm": name, "K": K, "batch": a.batch, "s_per_step": s,
                         "peak_gb": mem, "oom": s is None})
            if s is None:
                break                                  # deeper is only bigger
    print(f"\n[summary] {'arm':15s} {'K':>3} {'s/step':>8} {'peak GB':>8} {'vs 2real':>9}")
    base = {r["K"]: r["s_per_step"] for r in rows if r["arm"] == "2real" and not r["oom"]}
    for r in rows:
        st = "OOM" if r["oom"] else f"{r['s_per_step']:.3f}"
        sp = (f"{base[r['K']] / r['s_per_step']:.2f}x" if not r["oom"] and r["K"] in base
              else "")
        print(f"[summary] {r['arm']:15s} {r['K']:>3} {st:>8} {r['peak_gb']:>8.1f} {sp:>9}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"gpu": props.name, "gpu_gb": props.total_memory / 2 ** 30,
                       "H": a.H, "W": a.W, "agree": agreement, "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
