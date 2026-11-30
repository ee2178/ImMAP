#!/usr/bin/env python3
"""
What does the K-SPACE HYBRID look like -- the target's measured lines, the fully-sampled guide's
everywhere else (sb/i2sb_recon.py::kspace_hybrid) -- and is it a better bridge start than the
zero-filled image or the guide itself?

    python scripts/hybrid_start_preview.py                                 # knee R8, 6 val slices
    python scripts/hybrid_start_preview.py config/knee/guided/lggs_R8_g1.json --n 12 --out results/hybrid

Per slice, on the measured k-space as acquired (no added noise) and the operator's online maps:

    reference        the stored offline SENSE target
    zero-filled      E^H y                              (the zero-filled bridge start)
    guide            S^H F^-1 k_guide                   (the guide bridge start)
    hybrid           S^H F^-1 (y + (1-M) k_guide)       raw splice
    hybrid phase     ... guide rotated into the target's low-res phase, one LS scale
    hybrid ratio     ... guide times the low-res complex ratio target / guide

(the alignments use only the target's own ACS block and the guide's same lines: test-time
computable). PSNR / SSIM / NRMSE of each against the reference over the anatomy (the run's
metric_range), a table of the means, and one PNG per slice (images, then |x - reference| x 4).
"""
import argparse
import json
import os
import statistics
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from operators import FFT2D, Mask, Sense                              # noqa: E402
from operators.fourier import ifftc                                    # noqa: E402
from physics.mask import get_mask_cached, resolve_acs_lines            # noqa: E402
from sb.i2sb_recon import HYBRID_ALIGN, kspace_hybrid                  # noqa: E402
from training.common import prepare_measurement                        # noqa: E402
from training.metrics import compute_metrics                           # noqa: E402

DEFAULT_CONFIG = "config/knee/guided/lggs_R8_g1.json"


def preview_images(kspace, smaps, side, image, mri, generator=None):
    """{name: (1, 1, H, W) complex} for one slice (tensors batched (1, ...))."""
    mask = get_mask_cached(image, R=mri["R"], acs_lines=mri.get("acs_lines"),
                           mode=mri.get("mask_dist", "uniform"), offset=mri.get("mask_offset", 0),
                           center_frac=mri.get("center_frac"),
                           adjust_accel=mri.get("adjust_accel", False))
    acs = resolve_acs_lines(image.shape[-1], mri.get("acs_lines"), mri.get("center_frac"))
    y, _, extra = prepare_measurement(
        image=image, kspace=kspace, mask=mask, smaps=smaps, kspace_type="measurement_awgn",
        noise_std=0.0, noise_dist="uniform", whiten_kspace=False, generator=generator,
        online_smaps=mri.get("online_smaps") or "espirit",
        online_smaps_kws=dict(mri.get("online_smaps_kws") or {}, acs_lines=acs), need_smaps=True)
    S = extra["smaps"]
    E = Mask(mask) @ FFT2D() @ Sense(S)
    out = {"reference": image, "zero-filled": E.adjoint(y),
           "guide": (S.conj() * ifftc(side)).sum(1, keepdim=True)}
    for a in HYBRID_ALIGN:
        out["hybrid" if a == "none" else f"hybrid {a}"] = kspace_hybrid(y, E, side, align=a)
    return out


def hybrid_for_slices(cfg, samples, device=None, names=None):
    """{(volume, slice): {name: (H, W) complex numpy}} for chosen val slices of a run's config
    (notebooks/guided_method_compare.ipynb). `names` picks from preview_images' keys (default:
    the hybrids, plus "reference" -- the loader's target, for a scale check against a dump)."""
    from datasets.registry import build_loader
    from training.recon import _unpack
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    names = names or ["reference"] + ["hybrid" if a == "none" else f"hybrid {a}"
                                      for a in HYBRID_ALIGN]
    out = {}
    for vol, sl in samples:
        val = dict(cfg["data"]["val"])
        val.update(enumerate_slices=True, start_slice=int(sl), end_slice=int(sl) + 1,
                   volumes=[vol], batch_size=1, num_workers=0)
        batch = next(iter(build_loader(val, shuffle=False, drop_last=False)))
        kspace, smaps, image, _, _, side = _unpack(batch)
        if side is None or isinstance(side, dict):
            raise ValueError("needs a paired config with one guide slice (fastmri_paired)")
        kspace, smaps, image, side = (t.to(dev) for t in (kspace, smaps, image, side))
        with torch.no_grad():
            imgs = preview_images(kspace, smaps, side, image, cfg["mri"],
                                  torch.Generator(device=dev).manual_seed(0))
        out[(vol, int(sl))] = {k: imgs[k][0, 0].cpu().numpy() for k in names if k in imgs}
    return out


def save_png(path, imgs, flip=True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ref = imgs["reference"][0, 0].abs().cpu().numpy()
    sup = ref > 0
    rows, cols = np.where(sup) if sup.any() else (np.arange(ref.shape[0]), np.arange(ref.shape[1]))
    rs = slice(max(rows.min() - 6, 0), rows.max() + 7)
    cs = slice(max(cols.min() - 6, 0), cols.max() + 7)
    vmax = float(np.percentile(ref[sup] if sup.any() else ref, 99.9)) * 0.85
    names = list(imgs)
    f = (lambda a: a[::-1]) if flip else (lambda a: a)
    fig, ax = plt.subplots(2, len(names), figsize=(2.2 * len(names), 5.4))
    for j, n in enumerate(names):
        a = imgs[n][0, 0].abs().cpu().numpy()
        ax[0, j].imshow(f(a[rs, cs]), cmap="gray", vmin=0, vmax=vmax)
        ax[0, j].set_title(n, fontsize=9)
        ax[1, j].imshow(f((np.abs(a - ref) * sup * 4)[rs, cs]), cmap="inferno", vmin=0, vmax=vmax)
        for k in (0, 1):
            ax[k, j].set_xticks([]), ax[k, j].set_yticks([])
    ax[1, 0].set_ylabel("|x - ref| x 4", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", default=DEFAULT_CONFIG,
                    help="a guided-recon config (paired val data, mask, online-map settings)")
    ap.add_argument("--n", type=int, default=6, help="val slices")
    ap.add_argument("--out", default="results/hybrid_preview")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    import yaml
    from scripts.eval_guided_recon import _batched, val_subset
    from scripts.smaps_check import use_cluster_roots
    from training.recon import _unpack
    with open(a.config) as f:
        cfg = use_cluster_roots(yaml.safe_load(f))
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ds = val_subset(cfg)
    n = min(a.n, len(ds))
    rng = cfg["training"].get("metric_range", 1.0)
    os.makedirs(a.out, exist_ok=True)
    per = []
    for i in range(n):
        kspace, smaps, image, _, _, side = _unpack(_batched(ds[i]))
        if side is None or isinstance(side, dict):
            raise SystemExit("needs a paired config with one guide slice (fastmri_paired)")
        kspace, smaps, image, side = (t.to(dev) for t in (kspace, smaps, image, side))
        imgs = preview_images(kspace, smaps, side, image, cfg["mri"],
                              torch.Generator(device=dev).manual_seed(i))
        sup = image.abs() > 0
        row = {}
        for name, x in imgs.items():
            if name == "reference":
                continue
            m = compute_metrics(image.abs(), x.abs(), data_range=rng, mask=sup)
            row[name] = {k: float(v.mean() if torch.is_tensor(v) else v) for k, v in m.items()}
        per.append(row)
        save_png(os.path.join(a.out, f"slice{i:02d}.png"), imgs)
        print(f"  slice {i + 1}/{n}: " + "  ".join(f"{k} {v['psnr']:.2f}" for k, v in row.items()),
              flush=True)
    names = list(per[0])
    mean = {nm: {k: statistics.mean(p[nm][k] for p in per) for k in per[0][nm]} for nm in names}
    print(f"\n  {'start':16s}{'PSNR':>8s}{'SSIM':>8s}{'NRMSE':>9s}   (vs the reference, over the anatomy)")
    for nm, r in mean.items():
        print(f"  {nm:16s}{r['psnr']:8.2f}{r['ssim']:8.4f}{r['nrmse']:9.4f}")
    with open(os.path.join(a.out, "results.json"), "w") as f:
        json.dump({"config": a.config, "n": n, "mean": mean, "per_slice": per}, f, indent=2)
    print(f"\nwrote {a.out}/ (slice*.png, results.json)")


if __name__ == "__main__":
    main()
