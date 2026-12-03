#!/usr/bin/env python3
"""Does a contrast-transferred guide survive DATA CONSISTENCY? Each guide estimate x_p is put
through the CG step every sampler here uses, on the slice's FULL measurement:

    x = argmin ||y - E x||^2 + lam ||x - x_p||^2        (--iters CG steps from x_p)

i.e. the guide as a Tikhonov prior MEAN (the "trust start" of the ambiguous-space bridge notes).
Priors, per val slice:

    zero            x_p = 0: plain CG-SENSE with the same lam -- the baseline every prior must beat
    guide           the guide, one ACS-fitted complex gain (contrast wrong, structure right)
    ratio           the ratio-image transfer a0 w (scripts/acs_transfer.py step 0)
    <run>           each transfer net's x_syn (scripts/acs_transfer.py step 1; any method)

and, for reference, each prior on its own (no DC). The question: does the measurement put the
detail back into the blurred x_syn, and does x_syn then beat CG-SENSE -- i.e. does the transfer
carry information the coils do not already pin down?

The slices, measurement and operator are acs_transfer.py's (the same val slices, in the same
order, through the NCSR run's validation measurement), so the numbers line up with its tables:
psnr / ssim on magnitudes (peak 1, whole image), complex nrmse inside the anatomy.

    python scripts/acs_transfer_dc.py trained_nets/guided_recon/knee/s4_noise-vlow_supp/ncsr_lpds_R8_g1 \
        --nets .../act_base .../act_big --n 32 --lams 1e-3 1e-2 0.1 1 --out results/act_dc
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "scripts")]

from models.contrast_transfer import acs_images, build_transfer, local_gain  # noqa: E402
from acs_transfer import Scorer  # noqa: E402


def scalar_gain(a, b):
    return (b * a.conj()).sum() / a.abs().pow(2).sum().clamp_min(1e-30)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", help="the NCSR-LPDS run acs_transfer.py used (data, measurement)")
    p.add_argument("--ckpt", default="net_bestval.ckpt")
    p.add_argument("--nets", nargs="*", default=[], help="acs_transfer.py run dirs")
    p.add_argument("--net-ckpt", default="net_bestval.ckpt")
    p.add_argument("--n", type=int, default=32, help="val slices (acs_transfer.py's first n)")
    p.add_argument("--slices", default="12:25")
    p.add_argument("--seed", type=int, default=0, help="acs_transfer.py's --seed")
    p.add_argument("--lams", type=float, nargs="+", default=[1e-3, 1e-2, 0.1, 1.0])
    p.add_argument("--iters", type=int, default=30, help="CG steps (30: about converged)")
    p.add_argument("--sigma", type=float, default=2.0, help="the ratio prior's window")
    p.add_argument("--eps", type=float, default=0.01)
    p.add_argument("--panel", type=int, default=4, help="slices drawn (0 = none)")
    p.add_argument("--out", default="results/act_dc")
    a = p.parse_args()

    import dump_eval as de
    import training.recon as tr
    from datasets.registry import build_loader
    from evaluation.tasks import EVAL_KSPACE_TYPE, build_adapter, default_sigma, force_organ_mask
    from operators.truncate import Truncate
    from physics.mask import resolve_acs_lines
    from sb.i2sb_recon import cg_data_consistency
    from torch.utils.data import DataLoader, Subset

    os.chdir(REPO)
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg, ncsr, _, _ = de.load_run(a.run, dev, a.ckpt)
    force_organ_mask(cfg)
    cfg.setdefault("training", {})["val_kspace_type"] = EVAL_KSPACE_TYPE
    nets = []
    for d in a.nets:
        ck = torch.load(os.path.join(d, a.net_ckpt), map_location="cpu", weights_only=False)
        net = build_transfer(ck["params"]).to(dev).eval()
        net.load_state_dict(ck["model_state_dict"])
        nets.append((os.path.basename(os.path.normpath(d)), net))
        print(f"{nets[-1][0]}: {net.extra_repr()}, step {ck.get('step')}", flush=True)

    priors = ["zero", "guide", "ratio"] + [n for n, _ in nets]
    keys = ([f"{q} (no DC)" for q in priors if q != "zero"]
            + [f"{q} + DC lam {lam:g}" for lam in a.lams for q in priors])
    scorers = {k: Scorer([]) for k in keys}
    mri = cfg["mri"]
    got, shown = {}, []

    def hook(net_, y, E, sigma, guide):
        g = guide[:, 0] if guide.dim() == 5 else guide
        lines = resolve_acs_lines(y.shape[-1], mri["acs_lines"], mri.get("center_frac"))
        xa, wa = acs_images(y, E, g, lines)
        last = E.ops[-1] if hasattr(E, "ops") else None
        trunc = isinstance(last, Truncate)
        crop = last.forward if trunc else (lambda t: t)
        embed = last.adjoint if trunc else (lambda t: t)
        w, xa_c, wa_c = crop(g), crop(xa), crop(wa)
        om = got.get("om")                       # the loader's organ mask (the image grid)
        om = om.to(w.device).reshape(w.shape) if om is not None else None
        x_p = {"zero": torch.zeros_like(w),
               "guide": w * scalar_gain(wa_c, xa_c),
               "ratio": w * local_gain(wa_c, xa_c, a.sigma, a.eps)}
        with torch.no_grad():
            for name, net in nets:
                x_p[name] = net(w, xa_c, wa_c, mask=om)    # norm "mask" nets: in-anatomy stats
        out = {f"{q} (no DC)": x for q, x in x_p.items() if q != "zero"}
        for lam in a.lams:
            for q, x in x_p.items():
                out[f"{q} + DC lam {lam:g}"] = crop(cg_data_consistency(embed(x), y, E, lam,
                                                                        a.iters))
        got["imgs"] = out
        return E.adjoint(y)

    d = dict(cfg["data"]["val"])
    sl = tuple(int(s) for s in a.slices.split(":"))
    d.update(enumerate_slices=True, start_slice=sl[0], end_slice=sl[1], batch_size=1,
             num_workers=0)
    ds = build_loader(d, shuffle=False, drop_last=False).dataset
    idx = list(range(len(ds)))
    seed = a.seed + 10 ** 6                       # acs_transfer.py's val draw
    random.Random(seed).shuffle(idx)
    adapter = build_adapter("recon")
    real_forward, tr._forward = tr._forward, hook
    t0 = time.time()
    try:
        for k, i in enumerate(idx[:a.n]):
            batch = next(iter(DataLoader(Subset(ds, [i]), batch_size=1)))
            got["om"] = tr._unpack(batch)[3]            # for the hook: the adapter returns it after
            with torch.no_grad():
                gt, zf, om = adapter(ncsr, batch, cfg, dev, default_sigma(cfg),
                                     torch.Generator(device=dev).manual_seed(seed + k), {})
            om = torch.ones_like(gt.real, dtype=torch.bool) if om is None else om.bool()
            s = {"gt": gt.reshape(1, 1, *gt.shape[-2:]), "om": om.reshape(1, 1, *gt.shape[-2:])}
            for key, x in got["imgs"].items():
                scorers[key].add(x.reshape(s["gt"].shape), s, dev)
            if k < a.panel:
                shown.append((k, s["gt"].cpu(), s["om"].cpu(),
                              {q: got["imgs"][q].reshape(s["gt"].shape).cpu()
                               for q in got["imgs"]}))
            if (k + 1) % 8 == 0:
                print(f"  {k + 1}/{a.n} slices ({time.time() - t0:.0f} s)", flush=True)
    finally:
        tr._forward = real_forward

    res = {k: sc.result() for k, sc in scorers.items()}
    print(f"\n{a.n} val slices, {a.iters} CG steps; psnr / ssim whole image, nrmse in the anatomy")
    print(f"  {'prior':<34}{'psnr':>7}{'ssim':>8}{'nrmse':>8}")
    for k in keys:
        if k.endswith("(no DC)"):
            print(f"  {k:<34}{res[k]['psnr']:7.2f}{res[k]['ssim']:8.4f}{res[k]['nrmse']:8.4f}")
    for lam in a.lams:
        print(f"  -- DC lam {lam:g}")
        for q in priors:
            k = f"{q} + DC lam {lam:g}"
            print(f"  {q:<34}{res[k]['psnr']:7.2f}{res[k]['ssim']:8.4f}{res[k]['nrmse']:8.4f}")
    with open(os.path.join(a.out, "results.json"), "w") as f:
        json.dump(dict(vars(a), results=res), f, indent=1)

    if shown:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        best = {q: min(a.lams, key=lambda l_: res[f"{q} + DC lam {l_:g}"]["nrmse"])
                for q in priors}
        cols = [(f"{q}", f"{q} (no DC)") for q in priors if q != "zero"]
        cols += [(f"{q} + DC {best[q]:g}", f"{q} + DC lam {best[q]:g}") for q in priors]
        fig, ax = plt.subplots(2 * len(shown), len(cols) + 1,
                               figsize=(1.9 * (len(cols) + 1), 2.3 * 2 * len(shown)), squeeze=False)
        for r, (k, gt, om, imgs) in enumerate(shown):
            ys, xs = torch.nonzero(om[0, 0], as_tuple=True)
            box = (slice(int(ys.min()), int(ys.max()) + 1), slice(int(xs.min()), int(xs.max()) + 1))
            g = gt[0, 0].abs()[box]
            vmax = float(torch.quantile(g.flatten().float(), 0.995))
            for c, (lab, key) in enumerate(cols + [("target", None)]):
                x = gt[0, 0] if key is None else imgs[key][0, 0]
                ax[2 * r, c].imshow(np.flipud(x.abs()[box].numpy()), cmap="gray", vmin=0, vmax=vmax)
                if key is not None:
                    e = float(((x - gt[0, 0]).abs().pow(2) * om[0, 0]).sum().sqrt()
                              / (gt[0, 0].abs().pow(2) * om[0, 0]).sum().sqrt())
                    ax[2 * r, c].set_xlabel(f"{e:.3f}", fontsize=8)
                    res_ = ((x - gt[0, 0]).abs() * om[0, 0])[box] * 4
                    ax[2 * r + 1, c].imshow(np.flipud(res_.numpy()), cmap="inferno", vmin=0,
                                            vmax=vmax)
                else:
                    ax[2 * r + 1, c].axis("off")
                if r == 0:
                    ax[0, c].set_title(lab, fontsize=8)
            ax[2 * r, 0].set_ylabel(f"val {k}", fontsize=8)
        for x_ in ax.flat:
            x_.set_xticks([]), x_.set_yticks([])
        fig.suptitle(f"guide estimates without and with DC (best lam each, {a.iters} CG steps); "
                     "complex NRMSE in the anatomy; second rows |x - target| x4", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "dc_panel.png"), dpi=100)
        print(f"wrote {a.out}/results.json, dc_panel.png")


if __name__ == "__main__":
    main()
