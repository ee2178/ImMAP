"""Guide contrast transfer CALIBRATED ON THE ACS: step 0 (no training) and step 1 (a light net).

The earlier transfer nets (models/contrast_transfer.py::ContrastTransfer) saw the PD guide alone,
so they could only learn the average PD -> PDFS map. The measurement holds the target's own
contrast at low resolution -- the ACS block is fully sampled -- so here every transfer is
calibrated per slice on

    x_acs = E^H (c y)       the target through the ACS band
    w_acs = E^H (c E w)     the guide through the same band

(models/contrast_transfer.py::acs_images), and judged as a guide for NCSR-LPDS would use it:

    psnr / ssim     |x_syn| against |x_gt| (peak 1, the whole image)
    nrmse           complex, inside the anatomy -- what a code prediction has to get right
    R^2 layer k     1 - sum|A x_gt - A x_syn|^2 / sum|A x_gt|^2, A = NCSR layer k's analysis conv,
                    inside the anatomy (scripts/guide_transfer_probe.py's score)

Step 0, no training:
    zero-filled, x_acs                         what the measurement alone gives
    guide, ACS scalar gain                     w times one complex number fitted on the ACS
    guide, oracle scalar gain                  ... fitted on x_gt itself (the old transfer's floor)
    ratio(sigma, eps)                          local_gain: a(r) w, a fitted over a Gaussian window
    affine(sigma, eps)                         local_affine (guided filter): a(r) w + b(r)
  (sigma, eps) picked on training slices by the in-anatomy complex nrmse.
Step 1 (--method regress, the default): AcsContrastTransfer -- the 0.5M local-affine net, or
    --arch unet, one full-resolution UNet (--width 32 --levels 4 ~ 1.9M) -- started AT the best
    ratio transfer (its last layers are zero),
    trained on crops of training slices (L1 on the complex image, + --code-loss x the NCSR code
    error), validated every --val-every steps; net_bestval.ckpt by the in-anatomy nrmse.
Step 1 (--method i2sb): AcsBridgeTransfer, an I2SB bridge from the guide (--sb-start guide: one
    ACS-fitted complex gain; ratio: the ratio transfer) to the target, a small ADM UNet on
    [x_t, x1, x_acs, w_acs]; tau by the gap rule unless --tau; validated on the mean of
    --sb-samples reverse runs of --sb-nfe steps (seeded, the same draws every validation).
--norm mask (the default, 2026-12-03): every net's scales -- rms(x_acs), rms(w_acs), the bridge
    start's gain -- are computed inside the slice's anatomy, and a training crop carries its FULL
    slice's (add_stats / crop_batch), so crops and validation slices are scaled alike. --norm
    image is the old per-input whole-image scaling (act_base, act_code, act_unet, act_i2sb).

    python scripts/acs_transfer.py trained_nets/guided_recon/knee/s4_noise-vlow_supp/ncsr_lpds_R8_g1 \
        --name act_base --cache /gpfs/scratch/.../acs_transfer_cache.pt
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "scripts")]

from models.contrast_transfer import (STAT_KEYS, AcsContrastTransfer, acs_images,  # noqa: E402,F401
                                      bridge_endpoints, build_transfer, local_affine,
                                      local_gain, slice_stats)

KEYS = ("gt", "w", "xa", "wa", "zf", "om")


# ---- data ---------------------------------------------------------------------------------------
def collect(cfg, net, split, n, slices, seed, dev):
    """n slices of `split`, each through the run's validation-type measurement: dicts of the
    target, the guide as the net receives it, x_acs, w_acs, the zero-filled image and the organ
    mask, on the measured grid, on the CPU."""
    import training.recon as tr
    from datasets.registry import build_loader
    from evaluation.tasks import build_adapter, default_sigma
    from operators.truncate import Truncate
    from physics.mask import resolve_acs_lines
    from torch.utils.data import DataLoader, Subset

    d = dict(cfg["data"][split])
    d.update(enumerate_slices=True, start_slice=slices[0], end_slice=slices[1], batch_size=1,
             num_workers=0)
    ds = build_loader(d, shuffle=False, drop_last=False).dataset
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    adapter = build_adapter("recon")
    mri = cfg["mri"]
    got = {}

    def hook(net_, y, E, sigma, guide):
        g = guide[:, 0] if guide.dim() == 5 else guide
        lines = resolve_acs_lines(y.shape[-1], mri["acs_lines"], mri.get("center_frac"))
        xa, wa = acs_images(y, E, g, lines)
        last = E.ops[-1] if hasattr(E, "ops") else None
        crop = last.forward if isinstance(last, Truncate) else (lambda t: t)
        got.update(w=crop(g), xa=crop(xa), wa=crop(wa))
        return E.adjoint(y)

    real_forward = tr._forward
    tr._forward = hook
    out, t0 = [], time.time()
    try:
        for k, i in enumerate(idx[:n]):
            batch = next(iter(DataLoader(Subset(ds, [i]), batch_size=1)))
            ex = {}
            with torch.no_grad():
                gt, zf, om = adapter(net, batch, cfg, dev, default_sigma(cfg),
                                     torch.Generator(device=dev).manual_seed(seed + k), ex)
            if "w" not in got:
                raise SystemExit("this run's loader gives no guide (not a paired loader)")
            om = torch.ones_like(gt.real, dtype=torch.bool) if om is None else om.bool()
            s = dict(gt=gt, zf=zf, om=om, **got)
            out.append({key: s[key].reshape(1, 1, *gt.shape[-2:]).cpu() for key in KEYS})
            got.clear()
            if (k + 1) % 100 == 0:
                print(f"  {split}: {k + 1}/{min(n, len(idx))} ({time.time() - t0:.0f} s)",
                      flush=True)
    finally:
        tr._forward = real_forward
    return out


# ---- scoring ------------------------------------------------------------------------------------
class Scorer:
    """Accumulates the metrics of one method over slices."""

    def __init__(self, codes):
        self.codes = codes                         # [(layer, analysis conv)]
        self.s = dict(psnr=0.0, ssim=0.0, n=0, se=0.0, s2=0.0, ce={}, c2={})

    @torch.no_grad()
    def add(self, x, s, dev):
        from training.metrics import compute_metrics
        gt, om = s["gt"].to(dev), s["om"].to(dev)
        x = x.to(dev)
        m = compute_metrics(gt.abs(), x.abs(), data_range=1.0)
        self.s["psnr"] += float(m["psnr"]); self.s["ssim"] += float(m["ssim"]); self.s["n"] += 1
        self.s["se"] += float(((x - gt).abs().pow(2) * om).sum())
        self.s["s2"] += float((gt.abs().pow(2) * om).sum())
        for li, A in self.codes:
            c, ch = A(gt), A(x)
            pad = A.padding if isinstance(A.padding, int) else A.padding[0]
            mm = F.max_pool2d(om.float(), 2 * pad + 1, stride=2, padding=pad)
            mm = mm[..., :c.shape[-2], :c.shape[-1]] > 0
            self.s["ce"][li] = self.s["ce"].get(li, 0.0) + float(((c - ch).abs().pow(2) * mm).sum())
            self.s["c2"][li] = self.s["c2"].get(li, 0.0) + float((c.abs().pow(2) * mm).sum())

    def result(self):
        n = max(self.s["n"], 1)
        r = dict(psnr=self.s["psnr"] / n, ssim=self.s["ssim"] / n,
                 nrmse=math.sqrt(self.s["se"] / max(self.s["s2"], 1e-30)))
        for li in self.s["ce"]:
            r[f"R2_{li}"] = 1 - self.s["ce"][li] / max(self.s["c2"][li], 1e-30)
        return r


def score(fn, data, codes, dev):
    sc = Scorer(codes)
    for s in data:
        with torch.no_grad():
            sc.add(fn(s), s, dev)
    return sc.result()


def header(codes):
    return (f"  {'method':<34}{'psnr':>7}{'ssim':>8}{'nrmse':>8}"
            + "".join(f"{'R2 L' + str(li):>9}" for li, _ in codes))


def row(name, r, codes):
    return (f"  {name:<34}{r['psnr']:7.2f}{r['ssim']:8.4f}{r['nrmse']:8.4f}"
            + "".join(f"{r[f'R2_{li}']:9.3f}" for li, _ in codes))


def scalar_gain(a, b):
    """The complex c minimizing |b - c a|^2 over the slice."""
    return (b * a.conj()).sum() / a.abs().pow(2).sum().clamp_min(1e-30)


def baselines(dev):
    """name -> fn(sample) -> image, with the (sigma, eps) grids."""
    on = lambda s, k: s[k].to(dev)                                         # noqa: E731
    fixed = {
        "zero-filled": lambda s: on(s, "zf"),
        "x_acs": lambda s: on(s, "xa"),
        "guide, ACS scalar gain": lambda s: on(s, "w") * scalar_gain(on(s, "wa"), on(s, "xa")),
        "guide, oracle scalar gain": lambda s: on(s, "w") * scalar_gain(on(s, "w"), on(s, "gt")),
    }
    grid = {}
    for sig in (2, 4, 8, 16, 32):
        for eps in (1e-3, 1e-2, 1e-1):
            grid[("ratio", sig, eps)] = (lambda s, sig=sig, eps=eps: on(s, "w") * local_gain(
                on(s, "wa"), on(s, "xa"), sig, eps))

            def aff(s, sig=sig, eps=eps):
                a, b = local_affine(on(s, "wa"), on(s, "xa"), sig, eps)
                return a * on(s, "w") + b
            grid[("affine", sig, eps)] = aff
    return fixed, grid


# ---- training -----------------------------------------------------------------------------------
def anatomy_coords(data):
    """Per slice, the (N, 2) CPU tensor of its anatomy pixels -- computed ONCE, so crop_batch does
    no per-step nonzero (and no host work on the image tensors, which may live on the GPU)."""
    return [torch.nonzero(s["om"][0, 0].cpu()) for s in data]


def add_stats(data):
    """Each slice's in-anatomy slice_stats (rx, rw, c), from the FULL slice and its organ mask,
    stored on it: crop_batch hands them to every crop, so a norm="mask" net scales a crop exactly
    as it scales the whole slice at validation."""
    for s in data:
        s.update(slice_stats(s["xa"], s["wa"], s["om"]))
    return data


def crop_batch(data, B, size, gen, dev, coords=None):
    """B size x size crops (even offsets), centred on a random anatomy pixel 80% of the time.
    `coords`: anatomy_coords(data); the crops are cut wherever `data` lives (the GPU, after
    to_device) -- the same draws from `gen` as without it. The slices' STAT_KEYS (add_stats), when
    they have them, come along uncropped. `size` >= the slices: whole slices (a NormUnet bridge);
    slices of different sizes are then zero-padded at the bottom / right to the batch's largest."""
    out = {k: [] for k in ("gt", "w", "xa", "wa")}
    st = {k: [] for k in STAT_KEYS if k in data[0]}
    for _ in range(B):
        i = gen.randrange(len(data))
        s = data[i]
        H, W = s["gt"].shape[-2:]
        c = coords[i] if coords is not None else torch.nonzero(s["om"][0, 0].cpu())
        if gen.random() < 0.8 and len(c):
            j = gen.randrange(len(c))
            cy, cx = int(c[j, 0]), int(c[j, 1])
        else:
            cy, cx = gen.randrange(H), gen.randrange(W)
        y0 = 2 * (min(max(cy - size // 2, 0), max(H - size, 0)) // 2)
        x0 = 2 * (min(max(cx - size // 2, 0), max(W - size, 0)) // 2)
        for k in out:
            out[k].append(s[k][..., y0:y0 + size, x0:x0 + size])
        for k in st:
            st[k].append(s[k])
    hs, ws = max(t.shape[-2] for t in out["gt"]), max(t.shape[-1] for t in out["gt"])
    for k in out:
        out[k] = [F.pad(t, (0, ws - t.shape[-1], 0, hs - t.shape[-2])) for t in out[k]]
    out.update(st)
    return {k: torch.cat(v).to(dev) for k, v in out.items()}


def crop_stats(b):
    """crop_batch's per-crop stats, or None (slices without add_stats)."""
    return {k: b[k] for k in STAT_KEYS} if all(k in b for k in STAT_KEYS) else None


def to_device(data, dev):
    """Every slice's tensors moved to `dev` once (the 2026-12-02 run spent its time on the host
    cutting crops and copying them over: GPU at 2%)."""
    return [{k: v.to(dev) for k, v in s.items()} for s in data]


def train(model, train_data, val_data, codes, dev, a, out_dir, resume=None, deadline=None,
          params=None):
    """Train `model`; checkpoints at every validation (net.ckpt: everything a resume needs, the
    optimizer and crop RNG included; net_bestval.ckpt: the best val nrmse), history.json then too.
    `resume`: a net.ckpt to continue from (an older one without optimizer state restarts AdamW
    with a fresh 1000-step warmup at the schedule's lr). `deadline` (time.time() seconds): stop
    there with a resumable net.ckpt. `params`: the net's build params, saved with it (default
    model_params(a)). A net with a training_loss (the I2SB transfer) trains on that.
    -> True when all a.steps ran."""
    params = model_params(a) if params is None else params
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    warm = 1000

    def lr_at(t):
        if t < warm:
            return a.lr * (t + 1) / warm
        q = (t - warm) / max(a.steps - warm, 1)
        return a.lr_min + 0.5 * (a.lr - a.lr_min) * (1 + math.cos(math.pi * q))

    gen = random.Random(a.seed)
    start, best, hist, rewarm = 0, float("inf"), [], None
    if resume is not None:
        model.load_state_dict(resume["model_state_dict"])
        start = int(resume["step"])
        best = float(resume.get("best", float("inf")))
        hist = list(resume.get("hist", []))
        if "optimizer_state_dict" in resume:
            opt.load_state_dict(resume["optimizer_state_dict"])
        else:
            rewarm = start
        if "gen_state" in resume:
            gen.setstate(resume["gen_state"])
        else:
            gen = random.Random(a.seed + start)
        print(f"  resumed at step {start} (best val nrmse {best:.4f}"
              + (", fresh AdamW + warmup" if rewarm is not None else "") + ")", flush=True)
    coords = anatomy_coords(train_data)
    m = a.margin
    t0, tlog, run, n_run = time.time(), time.time(), torch.zeros((), device=dev), 0

    def save(t, r=None):
        ck = dict(model_state_dict=model.state_dict(), params=params, step=t,
                  val=r or {}, optimizer_state_dict=opt.state_dict(), gen_state=gen.getstate(),
                  best=best, hist=hist)
        torch.save(ck, os.path.join(out_dir, "net.ckpt.tmp"))
        os.replace(os.path.join(out_dir, "net.ckpt.tmp"), os.path.join(out_dir, "net.ckpt"))
        return ck

    for t in range(start, a.steps):
        if deadline and time.time() > deadline:
            save(t)
            print(f"  time budget reached at step {t}: net.ckpt saved, continue with --resume",
                  flush=True)
            return False
        lr = lr_at(t)
        if rewarm is not None and t - rewarm < warm:
            lr *= (t - rewarm + 1) / warm
        for g in opt.param_groups:
            g["lr"] = lr
        b = crop_batch(train_data, a.batch, a.crop, gen, dev, coords)
        st = crop_stats(b)
        if hasattr(model, "training_loss"):
            loss = model.training_loss(b["gt"], b["w"], b["xa"], b["wa"], m, stats=st)
        else:
            out = model(b["w"], b["xa"], b["wa"], stats=st)
            e = (out - b["gt"])[..., m:-m, m:-m]
            loss = e.abs().mean() / b["gt"][..., m:-m, m:-m].abs().mean()
        if a.code_loss and not hasattr(model, "training_loss"):
            cl = 0.0
            for _, A in codes:
                c = A(b["gt"])[..., m // 2:-(m // 2), m // 2:-(m // 2)]
                ch = A(out)[..., m // 2:-(m // 2), m // 2:-(m // 2)]
                cl = cl + (c - ch).abs().pow(2).mean() / c.abs().pow(2).mean()
            loss = loss + a.code_loss * cl / len(codes)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        run += loss.detach()                       # no host sync per step
        n_run += 1
        if a.log_every and (t + 1) % a.log_every == 0:
            print(f"  step {t + 1:6d}  loss {float(run) / n_run:.4f}  lr {lr:.2e}  "
                  f"{(time.time() - tlog) / a.log_every:.3f} s/step", flush=True)
            tlog = time.time()
        if (t + 1) % a.val_every == 0 or t + 1 == a.steps:
            model.eval()
            r = score(lambda s: model(s["w"].to(dev), s["xa"].to(dev), s["wa"].to(dev),
                                      mask=s["om"].to(dev)), val_data, codes, dev)
            model.train()
            hist.append(dict(step=t + 1, loss=float(run) / max(n_run, 1), **r))
            flag = ""
            if r["nrmse"] < best:
                best, flag = r["nrmse"], "  *best"
            ck = save(t + 1, r)
            if flag:
                torch.save({k: v for k, v in ck.items()
                            if k not in ("optimizer_state_dict", "gen_state")},
                           os.path.join(out_dir, "net_bestval.ckpt"))
            with open(os.path.join(out_dir, "history.json"), "w") as f:
                json.dump(hist, f, indent=1)
            print(f"  step {t + 1:6d}  loss {float(run) / max(n_run, 1):.4f}  "
                  + row("", r, codes).strip() + f"  ({time.time() - t0:.0f} s){flag}", flush=True)
            run, n_run = torch.zeros((), device=dev), 0
            tlog = time.time()
    return True


def model_params(a):
    if getattr(a, "method", "regress") == "i2sb":
        return dict(method="i2sb", start=a.sb_start, tau=a.tau, nfe=a.sb_nfe,
                    n_samples=a.sb_samples or 1, sigma=a.sigma, eps=a.eps,
                    model_channels=a.sb_width,
                    channel_mult=[int(c) for c in str(a.sb_mult).split(",")],
                    num_res_blocks=a.sb_res_blocks, image_size=a.crop, norm=a.norm,
                    backbone=a.sb_arch, nu_chans=a.nu_chans, nu_pools=a.nu_pools)
    return dict(arch=getattr(a, "arch", "affine"), width=a.width, levels=a.levels, down=a.down,
                hr_width=a.hr_width,
                hr_depth=a.hr_depth, sigma=a.sigma, eps=a.eps, norm=a.norm)


def panel(val_data, fns, path, n=3):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(fns)
    fig, ax = plt.subplots(n, len(names) + 1, figsize=(2.2 * (len(names) + 1), 2.6 * n))
    for i in range(n):
        s = val_data[i]
        gt = s["gt"][0, 0].abs().cpu()
        ys, xs = torch.nonzero(s["om"][0, 0].cpu(), as_tuple=True)
        box = ((int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1)
               if len(ys) else (0, gt.shape[0], 0, gt.shape[1]))
        vmax = float(torch.quantile(gt[box[0]:box[1], box[2]:box[3]].flatten(), 0.995))
        for j, nm in enumerate(names + ["target"]):
            img = gt if nm == "target" else fns[nm](s)[0, 0].detach().abs().cpu()
            if nm == "guide":
                img = img * vmax / max(float(torch.quantile(
                    img[box[0]:box[1], box[2]:box[3]].flatten(), 0.995)), 1e-12)
            ax[i, j].imshow(np.flipud(img[box[0]:box[1], box[2]:box[3]].numpy()), cmap="gray",
                            vmin=0, vmax=vmax)
            ax[i, j].set_axis_off()
            if i == 0:
                ax[i, j].set_title(nm, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", help="the NCSR-LPDS run whose data, measurement and codes are used")
    p.add_argument("--ckpt", default="net_bestval.ckpt")
    p.add_argument("--name", default="act_base", help="run dir name, next to the NCSR run")
    p.add_argument("--cache", default=None, help="a .pt of the collected slices (made if absent)")
    p.add_argument("--layers", type=int, nargs="+", default=[0, 15, 29])
    p.add_argument("--n-train", type=int, default=1000)
    p.add_argument("--n-val", type=int, default=64)
    p.add_argument("--n-select", type=int, default=64, help="training slices picking (sigma, eps)")
    p.add_argument("--slices", default="12:25")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--baselines-only", action="store_true")
    p.add_argument("--skip-baselines", action="store_true",
                   help="no step 0 (needs --sigma and --eps, the ratio transfer to start from)")
    # the net
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--levels", type=int, default=3)
    p.add_argument("--down", type=int, default=4)
    p.add_argument("--hr-width", type=int, default=32)
    p.add_argument("--hr-depth", type=int, default=4)
    p.add_argument("--method", choices=("regress", "i2sb"), default="regress",
                   help="regress: AcsContrastTransfer; i2sb: AcsBridgeTransfer (the bridge)")
    p.add_argument("--arch", choices=("affine", "unet"), default="affine",
                   help="regress: the 0.5M local-affine net, or one full-res UNet (--width "
                        "--levels; 32 x 4 ~ 1.9M)")
    p.add_argument("--sb-start", choices=("guide", "ratio"), default="guide",
                   help="i2sb: x1 = the guide (one ACS-fitted complex gain) or the ratio transfer")
    p.add_argument("--tau", type=float, default=None,
                   help="i2sb: bridge temperature (slice-relative units); default: the gap rule "
                        "on the training slices, 1.28 x rms(x0 - x1) / 2 in the anatomy")
    p.add_argument("--sb-nfe", type=int, default=None, help="i2sb: reverse steps (default 20)")
    p.add_argument("--sb-samples", type=int, default=None,
                   help="i2sb: reverse runs averaged per output (default 1; with --eval-only it "
                        "overrides the trained net's)")
    p.add_argument("--sb-arch", choices=("adm", "normunet"), default="adm",
                   help="i2sb: the regressor -- the ADM UNet (--sb-width/--sb-mult/"
                        "--sb-res-blocks) or the fastMRI NormUnet with the step by FiLM "
                        "(--nu-chans/--nu-pools; 8 x 4 ~ 0.6M). The NormUnet normalizes by its "
                        "input's own statistics: train it on whole slices (--crop 640)")
    p.add_argument("--nu-chans", type=int, default=8, help="i2sb normunet: top-level channels")
    p.add_argument("--nu-pools", type=int, default=4, help="i2sb normunet: pooling levels")
    p.add_argument("--sb-width", type=int, default=32, help="i2sb: ADM model_channels")
    p.add_argument("--sb-mult", default="1,2,2,4", help="i2sb: ADM channel_mult")
    p.add_argument("--sb-res-blocks", type=int, default=2, help="i2sb: ADM num_res_blocks")
    p.add_argument("--norm", choices=("mask", "image"), default="mask",
                   help="what the net's scales (rms of x_acs / w_acs, the start's gain) are "
                        "computed over: the slice's anatomy (mask; a crop uses its full slice's) "
                        "or the input's whole image (image: the nets before 2026-12-03, whose "
                        "crops and full slices disagree). A resumed / evaluated net keeps its own")
    p.add_argument("--sigma", type=float, default=None, help="default: the best ratio's")
    p.add_argument("--eps", type=float, default=None, help="default: the best ratio's")
    # training
    p.add_argument("--steps", type=int, default=100000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--crop", type=int, default=256)
    p.add_argument("--margin", type=int, default=32, help="crop border left out of the loss")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr-min", type=float, default=1e-5)
    p.add_argument("--code-loss", type=float, default=0.0)
    p.add_argument("--val-every", type=int, default=5000)
    p.add_argument("--log-every", type=int, default=1000, help="loss + s/step line; 0 = off")
    # running it
    p.add_argument("--resume", action="store_true",
                   help="continue from <out>/net.ckpt if there is one (step 0 is skipped; the "
                        "net's own sigma / eps are kept)")
    p.add_argument("--eval-only", action="store_true",
                   help="no training: the step-1 summary and val panel of <out>/net_bestval.ckpt")
    p.add_argument("--deadline", type=float, default=0,
                   help="time.time() seconds: stop there with a resumable net.ckpt (0 = none)")
    p.add_argument("--threads", type=int, default=None,
                   help="torch CPU threads (default: OMP_NUM_THREADS, else 4) -- torch's default "
                        "is every core of the NODE, which oversubscribes a cgroup's few")
    p.add_argument("--data-device", default="auto",
                   help="where the cached slices live while training: auto (the GPU when there "
                        "is one), cpu, cuda")
    a = p.parse_args()
    if a.method == "i2sb" and a.code_loss:
        p.error("--code-loss is a regression option (the bridge trains on its own x0 loss)")

    import dump_eval as de
    from evaluation.tasks import EVAL_KSPACE_TYPE, force_organ_mask

    torch.set_num_threads(a.threads or int(os.environ.get("OMP_NUM_THREADS") or 4))
    os.chdir(REPO)
    torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg, net, _, step = de.load_run(a.run, dev, a.ckpt)
    force_organ_mask(cfg)
    cfg.setdefault("training", {})["val_kspace_type"] = EVAL_KSPACE_TYPE
    sl = tuple(int(s) for s in a.slices.split(":"))
    if a.cache and os.path.exists(a.cache):
        c = torch.load(a.cache, weights_only=False)
        train_data, val_data = c["train"], c["val"]
        print(f"cached slices: {a.cache}", flush=True)
    else:
        t0 = time.time()
        train_data = collect(cfg, net, "train", a.n_train, sl, a.seed, dev)
        val_data = collect(cfg, net, "val", a.n_val, sl, a.seed + 10 ** 6, dev)
        print(f"collected in {time.time() - t0:.0f} s", flush=True)
        if a.cache:
            torch.save(dict(train=train_data, val=val_data), a.cache)
    train_data, val_data = train_data[:a.n_train], val_data[:a.n_val]
    print(f"{type(net).__name__} @ step {step}: {len(train_data)} train / {len(val_data)} val "
          f"slices, {tuple(train_data[0]['gt'].shape[-2:])}", flush=True)
    ddev = dev if a.data_device == "auto" else torch.device(a.data_device)
    if ddev.type != "cpu":
        t0 = time.time()
        train_data, val_data = to_device(train_data, ddev), to_device(val_data, ddev)
        print(f"slices on {ddev} ({time.time() - t0:.0f} s)", flush=True)

    out_dir = os.path.join(os.path.dirname(os.path.normpath(a.run)), a.name)
    resume = None
    if a.resume and os.path.exists(os.path.join(out_dir, "net.ckpt")):
        resume = torch.load(os.path.join(out_dir, "net.ckpt"), map_location=dev,
                            weights_only=False)
        if "best" not in resume:                  # a net.ckpt from before 2026-12-02's fix
            bv = os.path.join(out_dir, "net_bestval.ckpt")
            resume["best"] = (torch.load(bv, map_location="cpu", weights_only=False)["val"]
                              ["nrmse"] if os.path.exists(bv) else float("inf"))
    own = resume if resume is not None else (
        torch.load(os.path.join(out_dir, "net_bestval.ckpt"), map_location="cpu",
                   weights_only=False) if a.eval_only else None)
    params = None
    if own is not None:                           # the trained net's own architecture
        params = dict(own["params"])
        a.sigma, a.eps = params.get("sigma"), params.get("eps")
        a.norm = params.get("norm", "image")
        if params.get("method") == "i2sb" and a.eval_only:
            params.update({k: v for k, v in (("n_samples", a.sb_samples), ("nfe", a.sb_nfe))
                           if v is not None})
    if a.norm == "mask":                          # where the slices live (after to_device)
        add_stats(train_data), add_stats(val_data)

    codes = []
    for li in a.layers:
        A = net.layers[li].analysis.eval()
        for q in A.parameters():
            q.requires_grad_(False)
        codes.append((li, A))

    # ---- step 0 (skipped when continuing a trained net: its sigma / eps are its own)
    fixed, grid = baselines(dev)
    if a.skip_baselines and (a.sigma is None or a.eps is None):
        p.error("--skip-baselines needs --sigma and --eps")
    if own is None and not a.skip_baselines:
        sel = train_data[:a.n_select]
        print(f"\n#### step 0: picking (sigma, eps) on {len(sel)} training slices "
              f"(in-anatomy nrmse)")
        pick = {}
        for key, fn in grid.items():
            r = score(fn, sel, [], dev)
            print(f"  {key[0]:<7} sigma {key[1]:>3}  eps {key[2]:<6g}  nrmse {r['nrmse']:.4f}  "
                  f"psnr {r['psnr']:.2f}", flush=True)
            if key[0] not in pick or r["nrmse"] < pick[key[0]][1]:
                pick[key[0]] = (key, r["nrmse"])
        print(f"\n#### step 0 on {len(val_data)} val slices")
        print(header(codes))
        for name, fn in fixed.items():
            print(row(name, score(fn, val_data, codes, dev), codes), flush=True)
        for kind, (key, _) in pick.items():
            print(row(f"{kind} (sigma {key[1]}, eps {key[2]:g})",
                      score(grid[key], val_data, codes, dev), codes), flush=True)
        if a.baselines_only:
            return
        _, sig, eps = pick["ratio"][0]
        a.sigma = sig if a.sigma is None else a.sigma
        a.eps = eps if a.eps is None else a.eps

    # ---- step 1
    os.makedirs(out_dir, exist_ok=True)
    if params is None:
        if a.method == "i2sb":
            a.sb_nfe = a.sb_nfe or 20
            if a.tau is None:                     # the gap rule, in the bridge's own units
                se = s2 = 0.0
                for s in train_data[:a.n_select]:
                    om = s["om"].to(dev)
                    xa, wa = s["xa"].to(dev), s["wa"].to(dev)
                    x1, _, rx = bridge_endpoints(s["w"].to(dev), xa, wa, a.sb_start, a.sigma,
                                                 a.eps, slice_stats(xa, wa, om if a.norm == "mask"
                                                                    else None))
                    se += float(((s["gt"].to(dev) / rx - x1).abs().pow(2) * om).sum())
                    s2 += float(om.sum())
                a.tau = float(f"{1.28 * (se / max(s2, 1.0)) ** 0.5 / 2:.4g}")
                print(f"  bridge tau {a.tau:g} (gap rule on {a.n_select} training slices, "
                      f"start {a.sb_start})", flush=True)
        params = model_params(a)
    model = build_transfer(params).to(dev)
    if getattr(model, "backbone", None) == "normunet" and not a.eval_only:
        hw = max(max(s_["gt"].shape[-2:]) for s_ in train_data)
        if a.crop < hw:
            print(f"  WARNING: a NormUnet bridge on {a.crop} crops of up to {hw}-px slices: its "
                  "own normalization will see crops in training and whole slices at validation "
                  "(use --crop >= the slice)", flush=True)
    if not a.eval_only:
        if resume is None:
            with open(os.path.join(out_dir, "args.json"), "w") as f:
                json.dump(dict(vars(a), ncsr_step=step), f, indent=1)
        print(f"\n#### step 1: {model.extra_repr()} -> {out_dir}")
        print(f"  code loss {a.code_loss:g} on layers {a.layers}; {a.steps} steps, batch "
              f"{a.batch}, crop {a.crop}", flush=True)
        done = train(model, train_data, val_data, codes, dev, a, out_dir, resume=resume,
                     deadline=a.deadline or None, params=params)
        if not done:
            return

    ck = torch.load(os.path.join(out_dir, "net_bestval.ckpt"), map_location=dev,
                    weights_only=False)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    parts = {}

    def part(s, i):
        k = id(s)
        if k not in parts:
            with torch.no_grad():
                parts.clear()
                parts[k] = model(s["w"].to(dev), s["xa"].to(dev), s["wa"].to(dev),
                                 return_parts=True, mask=s["om"].to(dev))
        return parts[k][i]
    print(f"\n#### step 1, best val (step {ck['step']}), on {len(val_data)} val slices")
    print(header(codes))
    for i in (1, 2, 0):
        if model.part_names[i] is None:
            continue
        name = "net: " + model.part_names[i]
        print(row(name, score(lambda s: part(s, i), val_data, codes, dev), codes), flush=True)
    rkey = ("ratio", a.sigma, a.eps)
    ratio = (lambda s: s["w"].to(dev) * local_gain(s["wa"].to(dev), s["xa"].to(dev), a.sigma,
                                                   a.eps))
    panel(val_data, {"guide": lambda s: s["w"], "x_acs": lambda s: s["xa"],
                     "zero-filled": lambda s: s["zf"],
                     f"ratio s{rkey[1]:g}": lambda s: ratio(s).cpu(),
                     "net x_syn": lambda s: part(s, 0).cpu()},
          os.path.join(out_dir, "val_panel.png"))
    print(f"panel: {os.path.join(out_dir, 'val_panel.png')}")


if __name__ == "__main__":
    main()
