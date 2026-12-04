#!/usr/bin/env python3
"""Our timings at the DualCDL repo's benchmark settings, for its numbers to be compared with
(notes/dualcdl_borrowables.md; DualCDL group/lggs_speed.tex, spl/dropin.tex sec:speedmri). A100.

    python scripts/bench_vs_dualcdl.py --out results/bench_vs_dualcdl.json

1b. attn_only  the attention alone with q, k, v given, as DualCDL's bench_lggs.py times it.
1. attn     the guided group prox at DualCDL's "LGGS size" (group/table_lggs.tex): 64 complex keys,
            64 values, self window 1, guide window 3, G = 3 guides, one 128^2 latent; forward and
            forward + backward, the complex path and the planar + compiled training path, at
            the triton backend (materialized and not). Theirs, A100, the fused kernel, pidot:
            0.8 ms forward, 2.0 ms forward + backward. Ours includes the 1x1 projections
            (64 -> 64) and the group norm around the attention, theirs only the attention.
2. step     a knee training step (640 x 368, 15 coils, R 8, batch 1, Adam): our LPDSNet cell
            (MGLPDSNet K 30, M 169) as configured and under LGGS's speed flags, and lggs /
            lggs_dualcdl for scale. Theirs ("LPDS network, LPDSNet", spl/dropin.tex): 0.276 s
            before, 0.158 s after fast operators, no recomputation, CUDA graphs, csquare ESPIRiT
            (their step also runs ESPIRiT; ours takes fixed maps).
3. gram     E^H E on the knee operator: ours (2-D centred FFTs of every coil) against DualCDL's
            fast form (1-D FFTs along the readout-free axis, shifts moved to one image), forward
            and forward + backward, checked equal.
4. busy     each step's GPU kernel time against its wall time (torch.profiler): a step far from
            busy is launch-bound, where CUDA graphs pay (DualCDL: 1.3-2.2x in such steps).
5. m19      our LPDSNet at the size DualCDL timed (code/mri/denoisers.py lpdsnet: K 30, M 19, p 7,
            s 2, complex), as configured and under the speed flags.
9. gslayer  one GuideSplitLayer's pieces, forward and forward + backward, and the full step's
            top kernels (--gs-cells).
6. prof     where the time goes: the attention call's kernels at G = 1 and 3 (the triton kernels
            against the projections and the group norm around them), and each step's kernel count,
            kernel time (union of intervals), wall time, and host syncs (CUDA graphs need none).
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if not os.path.isdir(os.path.join(REPO, "models")):          # run from a copy outside the repo
    REPO = os.getcwd()
sys.path[:0] = [REPO, os.path.join(REPO, "scripts")]
if os.environ.get("BENCH_OVERLAY"):        # modules to try ahead of the repo's (e.g. operators/)
    sys.path.insert(0, os.environ["BENCH_OVERLAY"])

from models import build_model, compile_glue  # noqa: E402
from models.components import set_complex_mode  # noqa: E402
from models.guided_prox import GuidedGroupThreshold  # noqa: E402
from models.mg_lpds import set_planar_state  # noqa: E402
from operators.fourier import fftc, ifftc  # noqa: E402
import bench_guide_split as bgs  # noqa: E402
import make_guided_recon_configs as gen  # noqa: E402


def timed(fn, warmup=5, iters=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    return sorted(ts)[len(ts) // 2]


class mode:
    """planar state + compiled glue + planar complex conv (LGGS's training flags), or off."""

    def __init__(self, planar):
        self.p = planar

    def __enter__(self):
        self.keep = (set_planar_state(None), compile_glue.set_mode(None), set_complex_mode(None))
        set_planar_state(self.p)
        compile_glue.set_mode("inductor" if self.p else None)
        set_complex_mode("planar" if self.p else "gauss")

    def __exit__(self, *e):
        set_planar_state(self.keep[0])
        compile_glue.set_mode(self.keep[1])
        set_complex_mode(self.keep[2])


# ---- 1. the guided attention at DualCDL's LGGS size -------------------------------------------
def bench_attn(dev, res):
    B, D, h, w, G = 1, 64, 128, 128, 3
    for planar in (False, True):
        for mat in (True, False):
            with mode(planar):
                torch.manual_seed(0)
                p = GuidedGroupThreshold(D, Mh=D, window=1, guide_window=3, joint_softmax=True,
                                         sim_fun="pidistance", attn_backend="triton",
                                         triton_materialize=mat, dK=1, qk_init="torch").to(dev)
                z = torch.randn(B, D, h, w, dtype=torch.complex64, device=dev)
                gs = [torch.randn_like(z) for _ in range(G)]
                if planar:
                    z, gs = torch.cat([z.real, z.imag], 1), [torch.cat([g.real, g.imag], 1) for g in gs]
                z.requires_grad_(True)

                def fwd():
                    with torch.no_grad():
                        p(z, guide=gs, dual=True)

                def fb():
                    out, _ = p(z, guide=gs, dual=True)
                    out.abs().sum().backward()
                tf, tb = timed(fwd), timed(fb)
            key = f"attn {'planar' if planar else 'complex'} materialize={mat}"
            res[key] = dict(fwd_ms=1e3 * tf, fwd_bwd_ms=1e3 * tb)
            print(f"[attn] {key:34s} fwd {1e3 * tf:6.2f} ms  fwd+bwd {1e3 * tb:6.2f} ms   "
                  f"(DualCDL: 0.8 / 2.0)", flush=True)


# ---- 1b. the attention alone, as DualCDL's bench_lggs.py times it ----------------------------
def bench_attn_only(dev, res):
    """Like for like with DualCDL's 0.8 / 2.0 ms (fused), 2.9 (one call per guide), 2.1 ms
    (replicated query): q, k, v given (no projections, no group norm, no clip), self window 1 in
    closed form, the G guides at window 3, merged by logsumexp; gradients to every input. Ours:
    models/circulant_triton.py circulant_pi_attention (pidistance), per guide and replicated."""
    from models.circulant_triton import circulant_pi_attention
    B, C, DV, H, W, G, win = 1, 64, 64, 128, 128, 3, 3
    g = torch.Generator(device=dev).manual_seed(0)
    r = lambda *s_: torch.randn(*s_, device=dev, generator=g) / C ** 0.5    # noqa: E731
    qr, qi, kzr, kzi = (r(B, H * W, C) for _ in range(4))
    kgr, kgi = r(B * G, H * W, C), r(B * G, H * W, C)
    vz, vg = torch.rand(B, H * W, DV, device=dev), torch.rand(B * G, H * W, DV, device=dev)
    ins = [qr, qi, kzr, kzi, kgr, kgi, vz, vg]
    for t in ins:
        t.requires_grad_(True)

    def self_term():
        dr = (qr * kzr + qi * kzi).sum(-1)
        di = (qr * kzi - qi * kzr).sum(-1)
        return torch.sqrt(dr ** 2 + di ** 2 + 1e-8) - 0.5 * (kzr ** 2 + kzi ** 2).sum(-1)

    def merge(Lz, yz, Lg, yg):                  # Lg (B, G, HW), yg (B, G, HW, DV)
        L = torch.logsumexp(torch.cat([Lz[:, None], Lg], 1), 1)
        return (torch.exp(Lz - L)[..., None] * yz
                + (torch.exp(Lg - L[:, None])[..., None] * yg).sum(1))

    def replicated():
        yg, Lg = circulant_pi_attention(qr.repeat(G, 1, 1), kgr, vg, H, W, win,
                                        qi=qi.repeat(G, 1, 1), ki=kgi)
        return merge(self_term(), vz, Lg.view(B, G, -1), yg.view(B, G, H * W, DV))

    def per_guide():
        outs = [circulant_pi_attention(qr, kgr[j:j + 1], vg[j:j + 1], H, W, win, qi=qi,
                                       ki=kgi[j:j + 1]) for j in range(G)]
        return merge(self_term(), vz, torch.stack([o[1] for o in outs], 1),
                     torch.stack([o[0] for o in outs], 1))
    for name, f in (("replicated query", replicated), ("one call per guide", per_guide)):
        gy = torch.randn_like(f())

        def fb():
            torch.autograd.grad((f() * gy).sum(), ins)
        tf = timed(lambda: f().detach())
        tb = timed(fb)
        r_ = kernel_profile(fb)
        res[f"attn only {name}"] = dict(fwd_ms=1e3 * tf, fwd_bwd_ms=1e3 * tb, kernels=r_["kernels"],
                                         kernel_ms=r_["kernel_ms"])
        print(f"[attn only] {name:20s} fwd {1e3 * tf:5.2f} ms  fwd+bwd {1e3 * tb:5.2f} ms  "
              f"({r_['kernels']} kernels, {r_['kernel_ms']:.2f} ms of GPU)   DualCDL: replicated "
              f"2.1, per guide 2.9, fused 0.8 / 2.0", flush=True)


# ---- 2. knee training steps -----------------------------------------------------------------
def lpdsnet_block():
    with open(os.path.join(REPO, "config/knee/guided/lpdsnet_R8.json")) as f:
        return json.load(f)["model"]


def step_time(name, block, flags, dev, args, guided):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with bgs.speed_mode(flags):
        torch.manual_seed(0)
        net = build_model({"model": block}).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=1e-5)
        E = bgs.operator(640, 368, 15, 8, dev)
        x = torch.randn(1, 1, 640, 368, dtype=torch.complex64, device=dev)
        w = torch.randn_like(x)
        y = E.forward(x)

        def step():
            opt.zero_grad(set_to_none=True)
            out = net(y, guide=w, E=E) if guided else net(y, E=E)
            xh = out[0] if isinstance(out, tuple) else out
            (xh - x).abs().mean().backward()
            opt.step()
        s = timed(step, warmup=3, iters=7)
        busy = gpu_busy(step)
        del net, opt
    mem = torch.cuda.max_memory_allocated() / 2 ** 30
    print(f"[step] {name:28s} {s:.3f} s / step, peak {mem:.1f} GB, GPU busy {busy:.0%} of wall",
          flush=True)
    return dict(s=s, gb=mem, busy=busy)


def gpu_busy(step):
    """Summed CUDA kernel time of one step over its wall time (overlap ignored: kernels on one
    stream do not overlap in these nets)."""
    from torch.profiler import ProfilerActivity, profile
    torch.cuda.synchronize()
    t = time.perf_counter()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        step()
        torch.cuda.synchronize()
    wall = time.perf_counter() - t
    k = sum(e.device_time_total for e in prof.key_averages() if e.device_time_total > 0
            and e.self_device_time_total > 0) / 1e6
    return min(k / wall, 1.0)


def bench_steps(dev, res, args):
    lp = lpdsnet_block()
    res["step lpdsnet"] = step_time("lpdsnet (as configured)", lp, {}, dev, args, False)
    res["step lpdsnet+speed"] = step_time("lpdsnet + LGGS speed flags", lp,
                                          dict(gen.LGGS_SPEED_TRAINING), dev, args, False)
    for name in ("lggs", "lggs_dualcdl"):
        block, flags = bgs.cell(name)
        res[f"step {name}"] = step_time(name, block, flags, dev, args, True)


# ---- 3. the normal operator ---------------------------------------------------------------
class FastGram:
    """DualCDL's ops.SenseOp: with a column mask, E^H E = S^H F_W^H M F_W S (the readout FFT
    cancels), its shifts moved onto one image. maps (1, C, H, W), mask (1, 1, 1, W)."""

    def __init__(self, maps, mask):
        sh = lambda t: torch.fft.ifftshift(t, dim=-1)           # noqa: E731
        self.S, self.m = sh(maps), sh(mask)

    def __call__(self, x):
        xt = torch.fft.ifftshift(x, dim=-1)
        u = torch.fft.fft(self.S * xt, dim=-1, norm="ortho")
        v = (self.S.conj() * torch.fft.ifft(self.m * u, dim=-1, norm="ortho")).sum(1, keepdim=True)
        return torch.fft.fftshift(v, dim=-1)


def bench_gram(dev, res):
    """E.gram (now the 1-D form for line masks, operators/fourier.py) against the 2-D shift-free
    form it replaced and DualCDL's FastGram."""
    E = bgs.operator(640, 368, 15, 8, dev)
    maps = next(o for o in E.ops if hasattr(o, "smaps")).smaps
    mask = next(o for o in E.ops if getattr(o, "OP_KIND", None) == "kspace_diag").mask
    fast = FastGram(maps, mask[..., :1, :])
    w2 = torch.fft.ifftshift(mask.abs() ** 2, dim=(-2, -1))

    def two_d(x):
        U = torch.fft.fftn(maps * x, dim=(-2, -1), norm="ortho")
        v = torch.fft.ifftn(U * w2, dim=(-2, -1), norm="ortho")
        return torch.sum(maps.conj() * v, dim=1, keepdim=True)
    x = torch.randn(1, 1, 640, 368, dtype=torch.complex64, device=dev, requires_grad=True)
    with torch.no_grad():
        ref = two_d(x)
        err = {n: float((f(x) - ref).abs().max() / ref.abs().max())
               for n, f in (("E.gram", E.gram), ("fast", fast))}
    out = {}
    for name, f in (("2-D shift-free (before)", two_d), ("E.gram (1-D, now)", E.gram),
                    ("DualCDL FastGram (1-D)", fast)):
        tf = timed(lambda: f(x.detach()))
        tb = timed(lambda: f(x).abs().sum().backward())
        out[name] = dict(fwd_ms=1e3 * tf, fwd_bwd_ms=1e3 * tb)
        print(f"[gram] {name:26s} fwd {1e3 * tf:6.2f} ms  fwd+bwd {1e3 * tb:6.2f} ms", flush=True)
    print(f"[gram] max relative difference to the 2-D form {err}", flush=True)
    res["gram"] = dict(out, rel_err=err)


# ---- 5. LPDSNet at DualCDL's size ------------------------------------------------------------
def bench_m19(dev, res, args):
    lp = lpdsnet_block()
    m19 = dict(lp, params=dict(lp["params"], M=19))
    res["step lpdsnet M19"] = step_time("lpdsnet M 19", m19, {}, dev, args, False)
    res["step lpdsnet M19+speed"] = step_time("lpdsnet M 19 + speed flags", m19,
                                              dict(gen.LGGS_SPEED_TRAINING), dev, args, False)


# ---- 6. profiles ----------------------------------------------------------------------------
def kernel_profile(fn, top=0):
    """(kernel count, union kernel ms, wall ms without the profiler, host syncs, top kernels)."""
    import warnings
    from torch.profiler import ProfilerActivity, profile
    fn()
    torch.cuda.synchronize()
    wall = timed(fn, warmup=2, iters=5)
    torch.cuda.set_sync_debug_mode(1)
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        fn()
        torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode(0)
    syncs = sum("synchroniz" in str(w.message).lower() for w in ws)
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    ks = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    iv = sorted((e.time_range.start, e.time_range.end) for e in ks)
    busy, cur = 0, None
    for a, b in iv:
        if cur is None or a > cur[1]:
            if cur:
                busy += cur[1] - cur[0]
            cur = [a, b]
        else:
            cur[1] = max(cur[1], b)
    if cur:
        busy += cur[1] - cur[0]
    by = {}
    for e in ks:
        n = e.name[:70]
        t, c = by.get(n, (0, 0))
        by[n] = (t + e.time_range.elapsed_us(), c + 1)
    tops = sorted(by.items(), key=lambda kv: -kv[1][0])[:top]
    return dict(kernels=len(ks), kernel_ms=busy / 1e3, wall_ms=1e3 * wall, syncs=syncs,
                top=[(n, t / 1e3, c) for n, (t, c) in tops])


def bench_prof(dev, res, args):
    B, D, h, w = 1, 64, 128, 128
    for G in (1, 3):
        with mode(True):
            torch.manual_seed(0)
            p = GuidedGroupThreshold(D, Mh=D, window=1, guide_window=3, joint_softmax=True,
                                     sim_fun="pidistance", attn_backend="triton",
                                     triton_materialize=False, dK=1, qk_init="torch").to(dev)
            z = torch.randn(B, 2 * D, h, w, device=dev, requires_grad=True)
            gs = [torch.randn(B, 2 * D, h, w, device=dev) for _ in range(G)]

            def fb():
                out, _ = p(z, guide=gs, dual=True)
                out.abs().sum().backward()
            r = kernel_profile(fb, top=10)
        res[f"prof attn G{G}"] = r
        print(f"[prof] attn planar G {G}: wall {r['wall_ms']:.2f} ms, kernels {r['kernels']} "
              f"({r['kernel_ms']:.2f} ms), syncs {r['syncs']}", flush=True)
        for n, t, c in r["top"]:
            print(f"         {t:6.2f} ms  x{c:<4d} {n}", flush=True)
    lp = lpdsnet_block()
    cells = [("lpdsnet+speed", lp, dict(gen.LGGS_SPEED_TRAINING), False),
             ("lpdsnet M19+speed", dict(lp, params=dict(lp["params"], M=19)),
              dict(gen.LGGS_SPEED_TRAINING), False)]
    cells += [(n, *bgs.cell(n), True) for n in ("lggs", "lggs_dualcdl")]
    for name, block, flags, guided in cells:
        torch.cuda.empty_cache()
        with bgs.speed_mode(flags):
            torch.manual_seed(0)
            net = build_model({"model": block}).to(dev)
            opt = torch.optim.Adam(net.parameters(), lr=1e-5)
            E = bgs.operator(640, 368, 15, 8, dev)
            x = torch.randn(1, 1, 640, 368, dtype=torch.complex64, device=dev)
            wg = torch.randn_like(x)
            y = E.forward(x)

            def step():
                opt.zero_grad(set_to_none=True)
                out = net(y, guide=wg, E=E) if guided else net(y, E=E)
                xh = out[0] if isinstance(out, tuple) else out
                (xh - x).abs().mean().backward()
                opt.step()
            for _ in range(2):
                step()
            r = kernel_profile(step, top=8)
            del net, opt
        res[f"prof step {name}"] = r
        print(f"[prof] step {name:20s} wall {r['wall_ms']:7.1f} ms, kernels {r['kernels']:6d} "
              f"busy {r['kernel_ms']:7.1f} ms ({r['kernel_ms'] / r['wall_ms']:.0%}), "
              f"host syncs {r['syncs']}", flush=True)
        for n, t, c in r["top"]:
            print(f"         {t:7.1f} ms  x{c:<5d} {n}", flush=True)


# ---- 7. which DualCDL setting costs the kernels -----------------------------------------------
ABLATE = {"dK 1 unblended": dict(dK=1, adj_blend=False), "guide window 3": dict(guide_window=3),
          "Mh 16": dict(Mh=16), "anchor 0.25": dict(anchor=0.25), "complex_proj": dict(complex_proj=True)}


def bench_ablate(dev, res, args):
    """lggs plus ONE of lggs_dualcdl's settings at a time, and lggs_dualcdl minus one: step wall,
    kernel count, kernel time (the settings that cost no time -- inits, theta0, the zero-mean
    projection outside the step -- are left out)."""
    base, flags = bgs.cell("lggs")
    full, _ = bgs.cell("lggs_dualcdl")
    cells = [("lggs", base)]
    cells += [(f"lggs + {n}", dict(base, params=dict(base["params"], **kv))) for n, kv in ABLATE.items()]
    cells += [("lggs_dualcdl", full)]
    for n, kv in ABLATE.items():
        undo = {k: base["params"].get(k, {"anchor": 0.0, "complex_proj": False, "adj_blend": True}.get(k))
                for k in kv}
        cells.append((f"lggs_dualcdl - {n}", dict(full, params=dict(full["params"], **undo))))
    for name, block in cells:
        torch.cuda.empty_cache()
        with bgs.speed_mode(flags):
            torch.manual_seed(0)
            net = build_model({"model": block}).to(dev)
            opt = torch.optim.Adam(net.parameters(), lr=1e-5)
            E = bgs.operator(640, 368, 15, 8, dev)
            x = torch.randn(1, 1, 640, 368, dtype=torch.complex64, device=dev)
            wg = torch.randn_like(x)
            y = E.forward(x)

            def step():
                opt.zero_grad(set_to_none=True)
                out = net(y, guide=wg, E=E)
                (out[0] - x).abs().mean().backward()
                opt.step()
            for _ in range(2):
                step()
            r = kernel_profile(step)
            del net, opt
        res[f"ablate {name}"] = r
        print(f"[ablate] {name:34s} wall {r['wall_ms']:6.1f} ms  kernels {r['kernels']:6d}  "
              f"GPU {r['kernel_ms']:6.1f} ms ({r['kernel_ms'] / r['wall_ms']:.0%})", flush=True)


# ---- 9. where a GuideSplit layer's time goes ------------------------------------------------------
def _grab_layer_inputs(net, y, wg, E, idx=1):
    """The planar state and operands layer `idx` sees in a real forward (no grad)."""
    grab = {}
    L = net.layers[idx]

    def pre(mod, a, kw):
        grab["a"], grab["kw"] = a, kw
    hnd = L.register_forward_pre_hook(pre, with_kwargs=True)
    with torch.no_grad():
        net(y, guide=wg, E=E)
    hnd.remove()
    return L, grab["a"], grab["kw"]


def bench_gslayer(dev, res, args):
    """One GuideSplitLayer (planar, compiled glue, at the knee's code grid), forward + backward, as
    its pieces: the data gram, B_t z_t, the primal step, the gates, the guide's codes, the latent
    step, each residual dual (A x, W s, the glue, the clip) and R(s); then the whole layer, and the
    full training step's top kernels."""
    from models.guide_split import GuideSplitLayer, _glue_dual_pre, _glue_latent_step
    sp = os.environ.get("GS_SPEED", "1")          # the layer's speed switches, for an A/B:
    GuideSplitLayer.COMMUTE_GATE = sp != "0"      # 0 off, commute (COMMUTE_GATE only), 1 both
    GuideSplitLayer.FUSED_DUAL = sp == "1"
    print(f"[gslayer] COMMUTE_GATE {GuideSplitLayer.COMMUTE_GATE}, FUSED_DUAL "
          f"{GuideSplitLayer.FUSED_DUAL}", flush=True)
    from models.guided_lpds import _primal_step
    from models.lpds import _per_channel, gram
    for name in args.gs_cells:
        block, flags = bgs.cell(name)
        torch.cuda.empty_cache()
        with bgs.speed_mode(flags):
            torch.manual_seed(0)
            net = build_model({"model": block}).to(dev)
            E = bgs.operator(640, 368, 15, 8, dev)
            x0 = torch.randn(1, 1, 640, 368, dtype=torch.complex64, device=dev)
            wg = torch.randn_like(x0)
            y = E.forward(x0)
            L, a, kw = _grab_layer_inputs(net, y, wg, E)
            state, y_t, E_t, sigma = a[0], a[1], a[2], (a[3] if len(a) > 3 else kw.get("sigma"))
            cache = kw.get("cache") or {}
            cg = compile_glue.compiled

            def leaf(t):
                return t.detach().clone().requires_grad_(True)
            x, s, z_t, z_g, z_s = (leaf(state[i]) for i in (0, 2, 3, 4, 5))
            g = state[1].detach()
            with torch.no_grad():
                Ag0 = L.A_g(g)
                a_t, a_g = L._gate(L.gate_t, L.A_t(x), s), L._gate(L.gate_g, Ag0, s)
                v0 = [L.Wh_g(Ag0)]
            Ax_l, Ws_l = leaf(L.A_t(x).detach()), leaf(L.W_t(s).detach())
            arg_l = leaf(_glue_dual_pre(z_t.detach(), Ax_l.detach(), Ws_l.detach(), a_t))
            th = L.theta(sigma, ref=x).detach()
            parts = {
                "gram (E^H E x)": lambda: [gram(E_t, x, True)],
                "B_t z_t": lambda: [L.B_t(z_t)],
                "primal step (all)": lambda: list(cg(_primal_step)(
                    x, gram(E_t, x, True) - y_t, L.B_t(z_t), L.tau_x(sigma, ref=x), th)),
                "gates (1 in gate_dK)": lambda: list(L._gates(x, Ag0, s, None)),
                "guide codes A_g g, Wh_g": lambda: [L.Wh_g(L.A_g(g))],
                "latent step (2 Kh)": lambda: list(cg(_glue_latent_step)(
                    s, z_s, L.Kh(L.Wh_t, a_t, z_t), L.Kh(L.Wh_g, a_g, z_g),
                    _per_channel(L.tau_s(sigma, ref=s), s), th)),
                "dual t (all)": lambda: [L._dual_update(L.prox_t, z_t, L.A_t(x), L.W_t, a_t, s,
                                                        sigma)],
                "  A_t x": lambda: [L.A_t(x)],
                "  W_t s": lambda: [L.W_t(s)],
                "  glue z + Ax - aWs": lambda: [cg(_glue_dual_pre)(z_t, Ax_l, Ws_l, a_t)],
                "  clip (169 ch)": lambda: [L.prox_t(arg_l, sigma, None)[0]],
                "dual g (all)": lambda: [L._dual_update(L.prox_g, z_g, Ag0, L.W_g, a_g, s,
                                                        sigma)],
                "R(s) guided prox": lambda: [L.prox_s(z_s + s, v0, sigma, dict(cache))[0]],
                "whole layer": lambda: [t for t in L((x, g, s, z_t, z_g, z_s), y_t, E_t, sigma,
                                                     h=None, cache=dict(cache))[0]
                                        if t is not None and t.requires_grad],
            }
            out = {}
            print(f"[gslayer] {name}: code grid {tuple(z_t.shape)}, Ms {tuple(s.shape)}", flush=True)
            for pname, fn in parts.items():
                o = fn()
                rs = [torch.randn_like(t) for t in o]

                def fwd(fn=fn):
                    with torch.no_grad():
                        fn()

                def fb(fn=fn, rs=rs):
                    torch.autograd.backward(fn(), rs)
                tf, tb = timed(fwd, 3, 10), timed(fb, 3, 10)
                kp = kernel_profile(fb)
                out[pname] = dict(fwd_ms=1e3 * tf, fb_ms=1e3 * tb, kernels=kp["kernels"],
                                  kernel_ms=kp["kernel_ms"])
                print(f"[gslayer]   {pname:26s} fwd {1e3 * tf:6.2f} ms  fwd+bwd {1e3 * tb:6.2f} ms"
                      f"  kernels {kp['kernels']:4d} ({kp['kernel_ms']:6.2f} ms busy)", flush=True)
            res[f"gslayer {name}"] = out
            # the full step's top kernels
            opt = torch.optim.Adam(net.parameters(), lr=1e-5)

            def step():
                opt.zero_grad(set_to_none=True)
                o = net(y, guide=wg, E=E)
                (o[0] - x0).abs().mean().backward()
                opt.step()
            for _ in range(2):
                step()
            torch.cuda.reset_peak_memory_stats()
            r = kernel_profile(step, top=30)
            r["peak_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
            res[f"gsstep {name}"] = r
            print(f"[gsstep] {name}: wall {r['wall_ms']:.1f} ms, kernels {r['kernels']}, busy "
                  f"{r['kernel_ms']:.1f} ms ({r['kernel_ms'] / r['wall_ms']:.0%}), syncs "
                  f"{r['syncs']}, peak {r['peak_gb']:.1f} GB", flush=True)
            for n, t, c in r["top"]:
                print(f"         {t:7.1f} ms  x{c:<5d} {n}", flush=True)
            del net, opt


# ---- 8. online ESPIRiT ---------------------------------------------------------------------------
def bench_espirit(dev, res, args):
    """physics.online_smaps at the knee protocol (15 coils, 640 x 368, R 8, centre 4%, kernel 4,
    thresh_eig 0) on a smooth-map phantom: "eigdecomp" (accumulated G, batched eigh; what
    training runs) against "fast" (lag G, repeated squaring), with the subspace from the GPU SVD
    or the CPU float64 gram, and each against a float64 "eigdecomp" reference."""
    import math
    from physics.online_smaps import online_smaps
    from physics.mask import resolve_acs_lines
    C, H, W = 15, 640, 368
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H, device=dev), torch.linspace(-1, 1, W, device=dev),
                            indexing="ij")
    obj = ((xx / 0.75) ** 2 + (yy / 0.85) ** 2 < 1).to(torch.complex64)
    obj = obj * (1 + 0.3 * torch.cos(5 * xx) * torch.sin(3 * yy))
    maps = []
    for c in range(C):
        a = 2 * math.pi * c / C
        mag = torch.exp(-((xx - 1.4 * math.cos(a)) ** 2 + (yy - 1.4 * math.sin(a)) ** 2) / 1.2)
        maps.append(mag * torch.exp(1j * (0.6 * xx * math.cos(a) + 0.5 * yy * math.sin(a) + c)))
    S = torch.stack(maps)[None]
    S = S / S.abs().pow(2).sum(1, keepdim=True).sqrt()
    k = fftc(S * obj)
    g = torch.Generator(device=dev).manual_seed(0)
    k = k + 1e-3 * k.abs().max() * torch.randn(k.shape, dtype=k.dtype, device=dev, generator=g)
    m = torch.zeros(W, device=dev)
    m[::8] = 1
    c_ = round(0.04 * W)
    m[W // 2 - c_ // 2:W // 2 - c_ // 2 + c_] = 1
    mask = m.view(1, 1, 1, W).expand(1, 1, H, W)
    y = k * mask
    kws = dict(kernel_size=4, thresh_eig=0.0, maxit=10, acs_lines=resolve_acs_lines(W, None, 0.04))
    ref, lref = online_smaps(y.to(torch.complex128), mask.double(), return_lam=True,
                             espirit_method="eigdecomp", espirit_subspace="svd", **kws)
    inside = obj.abs()[None, None] > 0
    variants = [("eigdecomp", "svd", 12), ("fast", "svd", 12), ("fast", "gram", 12),
                ("fast", "gram", 8), ("fast", "gram", 6)]
    for meth, sub, sq in variants:
        kw = dict(kws, espirit_method=meth, espirit_subspace=sub, espirit_squarings=sq)
        f = lambda: online_smaps(y, mask, **kw)                         # noqa: E731
        t = timed(f, warmup=2, iters=5)
        torch.cuda.reset_peak_memory_stats()
        out, lam = online_smaps(y, mask, return_lam=True, **kw)
        gb = torch.cuda.max_memory_allocated() / 2 ** 30
        d = (out.to(ref.dtype) - ref).abs()
        r = dict(ms=1e3 * t, gb=gb, inside_max=float((d * inside).max()),
                 inside_mean=float((d * inside).sum() / inside.sum() / C), any_max=float(d.max()),
                 lam_max=float((lam.double() - lref).abs().max()))
        name = f"{meth}/{sub}" + (f"/{sq} sq" if meth == "fast" else "")
        res[f"espirit {name}"] = r
        print(f"[espirit] {name:18s} {r['ms']:7.1f} ms  peak {gb:.2f} GB   vs float64: inside max "
              f"{r['inside_max']:.1e} mean {r['inside_mean']:.1e}, anywhere {r['any_max']:.1e}, "
              f"lam {r['lam_max']:.1e}", flush=True)


def report_kernels():
    import models.clip_triton as ct
    print(f"[kernels] clip_triton state {dict(ct._STATE)}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts", nargs="+", default=["attn", "gram", "step"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--gs-cells", nargs="+", default=["guide_split_ms32_dualcdl"],
                    help="cells for the gslayer part")
    ap.add_argument("--no-cudnn-benchmark", action="store_true",
                    help="untuned cuDNN (train.py autotunes: training.cudnn_benchmark, default true)")
    ap.add_argument("--no-tf32", action="store_true", help="IEEE fp32 convs (cudnn.allow_tf32 off)")
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = not a.no_cudnn_benchmark
    if a.no_tf32:
        torch.backends.cudnn.allow_tf32 = False
    print(f"[bench] {torch.cuda.get_device_name()}, torch {torch.__version__}, cudnn.benchmark "
          f"{torch.backends.cudnn.benchmark}, cudnn.allow_tf32 {torch.backends.cudnn.allow_tf32}",
          flush=True)
    res = {}
    if "attn" in a.parts:
        bench_attn(dev, res)
    if "attn_only" in a.parts:
        bench_attn_only(dev, res)
    if "gram" in a.parts:
        bench_gram(dev, res)
    if "step" in a.parts:
        bench_steps(dev, res, a)
    if "m19" in a.parts:
        bench_m19(dev, res, a)
    if "prof" in a.parts:
        bench_prof(dev, res, a)
    if "ablate" in a.parts:
        bench_ablate(dev, res, a)
    if "espirit" in a.parts:
        bench_espirit(dev, res, a)
    if "gslayer" in a.parts:
        bench_gslayer(dev, res, a)
    report_kernels()
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
