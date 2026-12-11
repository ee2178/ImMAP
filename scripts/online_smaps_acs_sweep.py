#!/usr/bin/env python3
"""
When do the online coil maps really stop matching the offline ones? A sweep over the ACS width
and the measurement noise, at two singular-value (row-space) thresholds.

    python scripts/online_smaps_acs_sweep.py --config <run>/config.json --contrast pdfs

The online maps read ONLY the mask's contiguous centre (ESPIRiT on `acs_lines` phase-encode lines x
a readout band clamped to 32 rows), so the acceleration R itself does not enter them: the configs
fix center_frac 0.04 (15 lines at width 368) at every R. What does enter is the ACS width and the
noise on it. fastMRI's own protocol shrinks the centre with R (center_frac 0.08 at R4, 0.04 at R8;
0.32 / R gives ~10 lines at R12 and ~7 at R16), so the ACS axis doubles as "going deeper".

Per slice, per (ACS lines, noise std, row-space threshold): the online maps from the noisy
measurement at that ACS (the config's other online settings: kernel 4, no eigenvalue threshold,
the training's fast ESPIRiT), and the error floor they put under a reconstruction -- the SENSE
image of the FULLY SAMPLED data under them against the one under the offline maps (the training
target for PDFS; PD: the offline recipe computed here), as NRMSE / PSNR in the foreground, plus
the coil-map magnitude difference. Writes sweep.csv, summary.json, a plot of the median floor
against the ACS width, and residual panels for the first slice.
"""

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from datasets.fastmri.paired import PairedKneeDataset                 # noqa: E402
from operators.fourier import ifftc                                   # noqa: E402
from operators.noise import kspace_awgn                               # noqa: E402
from physics.mask import get_mask_cached                              # noqa: E402
from physics.object_mask import otsu_threshold                        # noqa: E402
from physics.online_smaps import online_smaps                         # noqa: E402
from physics.smaps import espirit                                     # noqa: E402

KEEP = ("split_csv", "kspace_roots", "start_slice", "end_slice", "target", "smap_root",
        "scale_fac", "side_scale_fac", "volume_scales", "volume_stat", "side_volume_stat",
        "volume_target")
OFFLINE = dict(acs_size=(32, 32), kernel_size=8, thresh_rowspace=0.05, thresh_eig=0.9)


def floats(s):
    return [float(v) for v in s.split(",")]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--contrast", default="pdfs", choices=("pdfs", "pd"))
    ap.add_argument("--split", default="val", choices=("train", "val"))
    ap.add_argument("--slices", default="12:25")
    ap.add_argument("--n", type=int, default=6, help="random slices (one per volume)")
    ap.add_argument("--acs", default="31,23,15,11,9,7,5", help="ACS line counts (odd)")
    ap.add_argument("--noise", default="0,0.001,0.005,0.015", help="k-space noise stds")
    ap.add_argument("--rowspace", default="0.05,0.02")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="results/online_smaps_acs_sweep")
    args = ap.parse_args()
    dev = torch.device(args.device)
    acs_list = [int(v) for v in args.acs.split(",")]
    noise_list, rs_list = floats(args.noise), floats(args.rowspace)

    cfg = json.load(open(args.config))
    d, mri = dict(cfg["data"][args.split]), cfg["mri"]
    d["start_slice"], d["end_slice"] = (int(v) for v in args.slices.split(":"))
    ds = PairedKneeDataset(**{k: d[k] for k in KEEP if k in d}, enumerate_slices=True)
    base = {k: v for k, v in (mri.get("online_smaps_kws") or {}).items() if k != "thresh_rowspace"}
    base = dict(dict(espirit_method="fast", espirit_subspace="gram"), **base,
                method=mri.get("online_smaps") or "espirit")
    out_dir = os.path.join(args.out, args.contrast)
    os.makedirs(out_dir, exist_ok=True)
    print(f"{args.contrast}: online base {base}; ACS {acs_list}; noise {noise_list}; "
          f"row-space {rs_list}", flush=True)

    rng = np.random.default_rng(args.seed)
    vols = rng.choice(len(ds.pairs), min(args.n, len(ds.pairs)), replace=False)
    items = []
    for v in vols:
        idx = [i for i, (pi, _) in enumerate(ds.index) if pi == v]
        items.append(idx[int(rng.integers(len(idx)))])
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    rows, panel = [], {}
    for si, idx in enumerate(items):
        name, sl = ds.item_id(idx)
        k_t, sm_t, img_t, _, _, k_g = ds[idx]
        k = (k_t if args.contrast == "pdfs" else k_g)[None].to(dev)
        img_t = img_t[None].to(dev)
        with torch.no_grad():
            s_off = (sm_t[None].to(dev) if args.contrast == "pdfs" else espirit(k, **OFFLINE))[0]
        coils = ifftc(k)[0]
        rss = coils.abs().pow(2).sum(0).sqrt()
        a = rss[None, None]
        fg = (a > otsu_threshold(a))[0, 0]
        x_off = (s_off.conj() * coils).sum(0).abs()
        peak = float(x_off[fg].max())
        for L in acs_list:
            mask = get_mask_cached(img_t, R=mri["R"], acs_lines=L, center_frac=None,
                                   mode=mri.get("mask_dist", "uniform"), offset=0,
                                   adjust_accel=False)
            for sig in noise_list:
                y, _ = kspace_awgn(k, mask, sig, "uniform", generator=gen)
                for rs in rs_list:
                    try:
                        with torch.no_grad():
                            s_on = online_smaps(y, mask, acs_lines=L,
                                                **dict(base, thresh_rowspace=rs))[0]
                    except Exception as err:                            # noqa: BLE001
                        print(f"  {name} sl{sl} ACS {L} noise {sig} rs {rs}: failed ({err})")
                        continue
                    x_on = (s_on.conj() * coils).sum(0).abs()
                    dd = x_on - x_off
                    mse = float(dd[fg].pow(2).mean())
                    dm = (s_on.abs() - s_off.abs()).pow(2).sum(0).sqrt()
                    rows.append(dict(volume=name, slice=int(sl), acs=L, noise=sig, rowspace=rs,
                                     nrmse_fg=float(dd[fg].norm() / x_off[fg].norm()),
                                     psnr_fg=float(10 * np.log10(peak ** 2 / max(mse, 1e-30))),
                                     map_diff_fg=float(dm[fg].mean())))
                    if si == 0 and sig == noise_list[0] and rs == rs_list[-1]:
                        panel[L] = (dd * fg).cpu()
        r = [q for q in rows if q["volume"] == name]
        print(f"{name} sl{sl}: noise-free, rowspace {rs_list[-1]:g}: " + ", ".join(
            f"ACS {q['acs']} {100 * q['nrmse_fg']:.2f}%" for q in r
            if q["noise"] == noise_list[0] and q["rowspace"] == rs_list[-1]), flush=True)
        if si == 0:
            panel["ref"] = x_off.cpu()
            panel["title"] = f"{args.contrast.upper()} {name} slice {sl}"

    with open(os.path.join(out_dir, "sweep.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summ = {}
    for L in acs_list:
        for sig in noise_list:
            for rs in rs_list:
                v = [q["nrmse_fg"] for q in rows if (q["acs"], q["noise"], q["rowspace"]) == (L, sig, rs)]
                p = [q["psnr_fg"] for q in rows if (q["acs"], q["noise"], q["rowspace"]) == (L, sig, rs)]
                if v:
                    summ[f"acs{L}_noise{sig:g}_rs{rs:g}"] = dict(
                        acs=L, noise=sig, rowspace=rs, n=len(v), nrmse_median=float(np.median(v)),
                        nrmse_max=float(np.max(v)), psnr_median=float(np.median(p)),
                        psnr_min=float(np.min(p)))
    json.dump(dict(config=args.config, contrast=args.contrast, base=base, summary=summ),
              open(os.path.join(out_dir, "summary.json"), "w"), indent=2)
    print(f"\n{'ACS':>4} {'noise':>7} " + " ".join(f"{'rs ' + format(rs, 'g'):>16}" for rs in rs_list)
          + "   (median [max] foreground NRMSE %)")
    for L in acs_list:
        for sig in noise_list:
            cells = []
            for rs in rs_list:
                e = summ.get(f"acs{L}_noise{sig:g}_rs{rs:g}")
                cells.append(f"{100 * e['nrmse_median']:7.3f} [{100 * e['nrmse_max']:6.3f}]" if e else f"{'-':>16}")
            print(f"{L:>4} {sig:>7g} " + " ".join(f"{c:>16}" for c in cells))
    _plot(os.path.join(out_dir, "floor_vs_acs.png"), summ, acs_list, noise_list, rs_list,
          args.contrast)
    _panels(os.path.join(out_dir, "residuals_vs_acs.png"), panel, acs_list)
    print(f"wrote {out_dir}")


def _plot(path, summ, acs_list, noise_list, rs_list, contrast):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(rs_list), figsize=(6.5 * len(rs_list), 4.6), sharey=True)
    axes = np.atleast_1d(axes)
    colors = plt.cm.viridis(np.linspace(0.05, 0.85, len(noise_list)))
    for ax, rs in zip(axes, rs_list):
        for c, sig in zip(colors, noise_list):
            xs = [L for L in acs_list if f"acs{L}_noise{sig:g}_rs{rs:g}" in summ]
            ys = [100 * summ[f"acs{L}_noise{sig:g}_rs{rs:g}"]["nrmse_median"] for L in xs]
            ax.plot(xs, ys, "o-", color=c, lw=2, ms=6, label=f"noise {sig:g}")
        ax.axvline(15, color="0.6", lw=1, ls="--", label="current ACS (15)")
        ax.set_yscale("log")
        ax.set_xlabel("ACS lines (online calibration)")
        ax.set_title(f"row-space threshold {rs:g}", fontsize=10)
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("SENSE floor vs offline, fg NRMSE (%) -- median")
    axes[-1].legend(frameon=False, fontsize=8)
    fig.suptitle(f"{contrast.upper()}: online-map error floor against the ACS width", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def _panels(path, panel, acs_list):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    Ls = [L for L in acs_list if L in panel]
    fig, axes = plt.subplots(1, len(Ls) + 1, figsize=(3.2 * (len(Ls) + 1), 4.6))
    ref = panel["ref"]
    vmax = float(ref.quantile(0.995))
    axes[0].imshow(ref, cmap="gray", vmin=0, vmax=vmax)
    axes[0].set_title("|x| offline", fontsize=9)
    r = 0.1 * vmax
    for a, L in zip(axes[1:], Ls):
        im = a.imshow(panel[L], cmap="RdBu_r", vmin=-r, vmax=r)
        a.set_title(f"ACS {L}: |x_on| - |x_off| (fg)", fontsize=9)
    fig.colorbar(im, ax=axes[-1], fraction=0.046)
    for a in axes:
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle(panel.get("title", "") + "  (noise-free, ±10% of peak)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=85)
    plt.close(fig)


if __name__ == "__main__":
    main()
