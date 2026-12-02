"""Can the TARGET's sparse codes be predicted from the guide -- linearly, or only nonlinearly?

NCSR-LPDS (and LGGS) see the guide only through linear maps: a conv A_g, value maps, an
attention average. scripts/guide_ablation.py found NCSR's guide prediction nearly orthogonal to
the target's code. This asks whether that is a CAPACITY limit of a linear guide path: fit
predictors of the ground-truth codes c = A x_gt (A: a trained NCSR layer's analysis conv) on
training slices, and score them on val slices by

    R^2  = 1 - sum |c - c_hat|^2 / sum |c|^2         (1 = perfect, 0 = predicting zero)
    l1   = sum |c - c_hat| / sum |c|                 (what the l1 prior pays, relative)

inside the anatomy. Predictors (real-valued nets on [Re, Im] channels, so "linear" is widely
linear; each ends in a stride-2 conv onto A's code grid):

    A x_zf           the zero-filled image's code (no fitting): what the measurement alone gives
    lin(.)           one 21x21 conv (receptive field ~ the CNN's)
    cnn(.)           3 full-res + 4 half-res 3x3 conv-ReLU layers, then 1x1 (~0.7M params)

on the guide w alone, the zero-filled image alone, and both. Reading it:
    cnn(w) >> lin(w)                 the PD -> PDFS code map needs a nonlinearity
    cnn(w, zf) - cnn(zf) vs lin(w, zf) - lin(zf)
                                     what the guide adds beyond the measurement, with and without one

    python scripts/guide_transfer_probe.py trained_nets/guided_recon/knee/s4_noise-vlow_supp/ncsr_lpds_R8_g1
"""
import argparse
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "scripts")]


# ---- data: (target, zero-filled, guide, organ mask) per slice, the dump's measurement ---------
def collect(run_dir, cfg, net, split, n, slices, seed, dev):
    """n slices of `split` (one measurement each, the val-type measurement the dump makes): the
    target, the zero-filled image E^H y, the fully-sampled guide under the operator's maps (all
    in the dump's frame) and the organ mask, on the CPU."""
    import training.recon as tr
    from datasets.registry import build_loader
    from evaluation.tasks import build_adapter, default_sigma
    from torch.utils.data import DataLoader, Subset

    d = dict(cfg["data"][split])
    d.update(enumerate_slices=True, start_slice=slices[0], end_slice=slices[1], batch_size=1,
             num_workers=0)
    ds = build_loader(d, shuffle=False, drop_last=False).dataset
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    adapter = build_adapter("recon")
    real_forward = tr._forward
    tr._forward = lambda net_, y, E, sigma, guide: E.adjoint(y)       # noqa: E731 (no net run)
    out = []
    try:
        for k, i in enumerate(idx[:n]):
            batch = next(iter(DataLoader(Subset(ds, [i]), batch_size=1)))
            ex = {}
            with torch.no_grad():
                gt, zf, om = adapter(net, batch, cfg, dev, default_sigma(cfg),
                                     torch.Generator(device=dev).manual_seed(seed + k), ex)
            if "guide" not in ex:
                raise SystemExit("this run's loader gives no guide (not a paired loader)")
            g = ex["guide"]
            om = torch.ones_like(gt.real, dtype=torch.bool) if om is None else om.bool()
            out.append(tuple(t.reshape(t.shape[-2:]).cpu() for t in (gt, zf, g, om)))
    finally:
        tr._forward = real_forward
    return out


# ---- predictors ---------------------------------------------------------------------------------
def ri(*xs):
    """complex (B, 1, H, W) images -> real (B, 2n, H, W) [Re, Im, ...]."""
    return torch.cat([torch.cat([x.real, x.imag], 1) for x in xs], 1)


def to_c(t):
    M = t.shape[1] // 2
    return torch.complex(t[:, :M], t[:, M:])


class Lin(nn.Module):
    def __init__(self, cin, M, k=21):
        super().__init__()
        self.c = nn.Conv2d(cin, 2 * M, k, stride=2, padding=(k - 1) // 2, bias=False)

    def forward(self, x):
        return to_c(self.c(x))


class CNN(nn.Module):
    def __init__(self, cin, M, w=64):
        super().__init__()
        L = [nn.Conv2d(cin, w, 3, padding=1), nn.ReLU(),
             nn.Conv2d(w, w, 3, padding=1), nn.ReLU(),
             nn.Conv2d(w, w, 3, padding=1), nn.ReLU(),
             nn.Conv2d(w, 2 * w, 3, stride=2, padding=1), nn.ReLU()]
        for _ in range(3):
            L += [nn.Conv2d(2 * w, 2 * w, 3, padding=1), nn.ReLU()]
        L += [nn.Conv2d(2 * w, 2 * M, 1)]
        self.f = nn.Sequential(*L)

    def forward(self, x):
        return to_c(self.f(x))


INPUTS = {"w": lambda gt, zf, g: ri(g), "zf": lambda gt, zf, g: ri(zf),
          "w+zf": lambda gt, zf, g: ri(g, zf)}


def crops(data, B, size, dev, gen):
    """B random size x size crops (even offsets: the stride-2 grid lines up) of random slices."""
    out = [[], [], []]
    for _ in range(B):
        gt, zf, g, _ = data[gen.randrange(len(data))]
        H, W = gt.shape
        y0 = 2 * gen.randrange(max((H - size) // 2, 1))
        x0 = 2 * gen.randrange(max((W - size) // 2, 1))
        for j, t in enumerate((gt, zf, g)):
            out[j].append(t[y0:y0 + size, x0:x0 + size])
    return [torch.stack(o)[:, None].to(dev) for o in out]


def score(pred_fn, A, data, dev):
    """R^2 and l1 ratio of predicted codes inside the anatomy (the organ mask, max-pooled onto
    the code grid and dilated by A's half-width), over every val slice."""
    se = s2 = l1 = s1 = 0.0
    pad = A.padding
    with torch.no_grad():
        for gt, zf, g, om in data:
            gt, zf, g = (t[None, None].to(dev) for t in (gt, zf, g))
            c = A(gt)
            ch = pred_fn(gt, zf, g)
            m = F.max_pool2d(om[None, None].float().to(dev), 2 * pad + 1, stride=2, padding=pad)
            m = m[..., :c.shape[-2], :c.shape[-1]] > 0
            e = (c - ch).abs()
            se += float((e.pow(2) * m).sum()); s2 += float((c.abs().pow(2) * m).sum())
            l1 += float((e * m).sum()); s1 += float((c.abs() * m).sum())
    return 1 - se / s2, l1 / s1


def fit(model, inp, A, train, steps, dev, size=128, B=16, lr=1e-3, seed=0):
    gen = random.Random(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        gt, zf, g = crops(train, B, size, dev, gen)
        with torch.no_grad():
            c = A(gt)
        loss = (model(INPUTS[inp](gt, zf, g)) - c).abs().pow(2).mean() / c.abs().pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", help="an NCSR-LPDS run dir (its analysis convs define the codes)")
    p.add_argument("--ckpt", default="net_bestval.ckpt")
    p.add_argument("--layers", type=int, nargs="+", default=[0, 15, 29])
    p.add_argument("--n-train", type=int, default=400)
    p.add_argument("--n-val", type=int, default=64)
    p.add_argument("--slices", default="12:25")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    import dump_eval as de
    from evaluation.tasks import EVAL_KSPACE_TYPE, force_organ_mask

    os.chdir(REPO)
    torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg, net, _, step = de.load_run(a.run, dev, a.ckpt)
    force_organ_mask(cfg)
    cfg.setdefault("training", {})["val_kspace_type"] = EVAL_KSPACE_TYPE
    sl = tuple(int(s) for s in a.slices.split(":"))
    t0 = time.time()
    train = collect(a.run, cfg, net, "train", a.n_train, sl, a.seed, dev)
    val = collect(a.run, cfg, net, "val", a.n_val, sl, a.seed + 10 ** 6, dev)
    print(f"{type(net).__name__} @ step {step}: {len(train)} train / {len(val)} val slices "
          f"({time.time() - t0:.0f} s)", flush=True)

    for li in a.layers:
        A = net.layers[li].analysis.eval()
        for q in A.parameters():
            q.requires_grad_(False)
        M = A.conv_real.out_channels
        print(f"\n#### codes of layer {li}'s analysis conv (M = {M}, {A.conv_real.kernel_size[0]}x"
              f"{A.conv_real.kernel_size[0]}, stride {A.conv_real.stride[0]})")
        print(f"  {'predictor':<16}{'R^2':>8}{'l1':>8}{'params':>10}{'time':>7}")
        r2, l1 = score(lambda gt, zf, g: A(zf), A, val, dev)
        print(f"  {'A x_zf':<16}{r2:8.3f}{l1:8.3f}{'-':>10}{'-':>7}", flush=True)
        for kind in ("lin", "cnn"):
            for inp in ("w", "zf", "w+zf"):
                cin = 2 * (2 if inp == "w+zf" else 1)
                model = (Lin(cin, M) if kind == "lin" else CNN(cin, M)).to(dev)
                t1 = time.time()
                fit(model, inp, A, train, a.steps, dev, seed=a.seed)
                model.eval()
                r2, l1 = score(lambda gt, zf, g: model(INPUTS[inp](gt, zf, g)), A, val, dev)
                npar = sum(q.numel() for q in model.parameters())
                print(f"  {kind + '(' + inp + ')':<16}{r2:8.3f}{l1:8.3f}{npar:10d}"
                      f"{time.time() - t1:6.0f}s", flush=True)


if __name__ == "__main__":
    main()
