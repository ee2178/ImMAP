#!/usr/bin/env python3
"""
Offline vs online coil maps, and offline-style 48x48 / kernel-6 ESPIRiT, on a few random knee
slices, for the PDFS target or the PD guide, at two singular-value (row-space) thresholds.

    python scripts/smaps_offline_online_acs48.py --config <run>/config.json --contrast pdfs
    python scripts/smaps_offline_online_acs48.py --config <run>/config.json --contrast pd

Map sets per slice (ESPIRiT's row-space cut `thresh_rowspace` is the singular-value threshold,
relative to the largest singular value of the calibration matrix; 0.05 everywhere until now):

    offline       the REFERENCE. PDFS: the stored maps the target is built from (ESPIRiT on the
                  fully sampled k-space, 32 x 32 ACS, kernel 8, thresh_eig 0.9, rowspace 0.05:
                  scripts/make_espirit_smaps.py). PD has no stored maps: the same recipe, computed
                  here.
    online        what the nets' operator uses: ESPIRiT from the measurement's own ACS (the R mask's
                  centre lines x a readout band clamped to 32; the config's online_smaps_kws --
                  kernel 4, no eigenvalue threshold), physics/online_smaps.py
    online_sv02   the same, row-space threshold 0.02
    acs48         ESPIRiT on the fully sampled 48 x 48 centre, kernel 6, thresh_eig 0.9, rowspace 0.05
    acs48_sv02    the same, row-space threshold 0.02

and the SENSE image each one gives from the fully sampled data, x = S^H F^-1 k (with unit-RSS maps
the least-squares solution of F S x = k). For PDFS |x_offline| is the training target, so
|x_online| - |x_offline| is the error floor the online operator puts under every reconstruction.

Map differences are of MAGNITUDES, | |s_c| - |s'_c| |: ESPIRiT maps carry an arbitrary per-pixel
phase common to all coils, so a complex difference would mostly measure that phase. Per slice:
one figure of the reference maps (strongest coils) and every set's magnitude difference from them,
with the RSS over coils of that difference; one figure of the SENSE magnitudes' residuals against
the reference. Numbers (foreground = Otsu on the coil RSS) in summary.json.
"""

import argparse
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
from physics.mask import get_mask_cached, resolve_acs_lines           # noqa: E402
from physics.object_mask import otsu_threshold                        # noqa: E402
from physics.online_smaps import online_smaps                         # noqa: E402
from physics.smaps import espirit                                     # noqa: E402

KEEP = ("split_csv", "kspace_roots", "start_slice", "end_slice", "target", "smap_root",
        "scale_fac", "side_scale_fac", "volume_scales", "volume_stat", "side_volume_stat",
        "volume_target")
OFFLINE = dict(acs_size=(32, 32), kernel_size=8, thresh_rowspace=0.05, thresh_eig=0.9)


def combine(smaps, coils):
    return (smaps.conj() * coils).sum(0)


def pick_items(ds, n, seed):
    """n random volumes, one random slice in each."""
    rng = np.random.default_rng(seed)
    vols = rng.choice(len(ds.pairs), min(n, len(ds.pairs)), replace=False)
    items = []
    for v in vols:
        idx = [i for i, (pi, _) in enumerate(ds.index) if pi == v]
        items.append(idx[int(rng.integers(len(idx)))])
        print(f"  volume {ds.item_id(idx[0])[0]}: slices {ds.index[idx[0]][1]}.."
              f"{ds.index[idx[-1]][1]} available", flush=True)
    return items


def map_sets(ds, idx, mri, contrast, online_kws, acs, sv, sigma, gen, dev):
    k_t, sm_t, img_t, _, _, k_g = ds[idx]
    k = (k_t if contrast == "pdfs" else k_g)[None].to(dev)
    img_t = img_t[None].to(dev)
    W = k.shape[-1]
    mask = get_mask_cached(img_t, R=mri["R"], acs_lines=mri.get("acs_lines"),
                           mode=mri.get("mask_dist", "uniform"), offset=0,
                           center_frac=mri.get("center_frac"),
                           adjust_accel=mri.get("adjust_accel", False) or False)
    y, _ = kspace_awgn(k, mask, sigma, "uniform", generator=gen)
    lines = resolve_acs_lines(W, mri.get("acs_lines"), mri.get("center_frac"))
    a48 = dict(OFFLINE, acs_size=(acs[0], acs[0]), kernel_size=acs[1])
    with torch.no_grad():
        maps = {"offline": (sm_t[None].to(dev) if contrast == "pdfs"
                            else espirit(k, **OFFLINE))[0]}
        maps["online"] = online_smaps(y, mask, acs_lines=lines, **online_kws)[0]
        maps[f"online_sv{sv:g}"] = online_smaps(y, mask, acs_lines=lines,
                                                **dict(online_kws, thresh_rowspace=sv))[0]
        maps[f"acs{acs[0]}"] = espirit(k, **a48)[0]
        maps[f"acs{acs[0]}_sv{sv:g}"] = espirit(k, **dict(a48, thresh_rowspace=sv))[0]
    ref_img = img_t[0, 0] if contrast == "pdfs" else None
    return k[0], ref_img, maps, lines


def stats(maps, coils, fg):
    x = {n: combine(s, coils) for n, s in maps.items()}
    ref = x["offline"].abs()
    peak = float(ref[fg].max())
    out = {"offline": dict(support_frac_fg=float((maps["offline"].abs().sum(0) > 0)[fg]
                                                 .float().mean()))}
    for n in maps:
        if n == "offline":
            continue
        d = x[n].abs() - ref
        dm = (maps[n].abs() - maps["offline"].abs()).pow(2).sum(0).sqrt()   # RSS over coils
        out[n] = dict(
            sense_psnr_fg=float(10 * np.log10(peak ** 2 / max(float(d[fg].pow(2).mean()), 1e-30))),
            sense_nrmse_fg=float(d[fg].norm() / ref[fg].norm()),
            sense_nrmse_all=float(d.norm() / ref.norm()),
            map_mag_diff_rss_fg_mean=float(dm[fg].mean()),
            map_mag_diff_rss_fg_p99=float(dm[fg].quantile(0.99)),
            support_frac_fg=float((maps[n].abs().sum(0) > 0)[fg].float().mean()))
    return x, out


def fig_maps(path, title, maps, fg, ncoils=4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    off = maps["offline"]
    coils = off.abs().pow(2).sum(dim=(-2, -1)).argsort(descending=True)[:ncoils].tolist()
    others = [n for n in maps if n != "offline"]
    fig, axes = plt.subplots(1 + len(others), ncoils + 1,
                             figsize=(3 * (ncoils + 1), 2.9 * (1 + len(others))))
    for j, c in enumerate(coils):
        im = axes[0, j].imshow(off[c].abs().cpu(), cmap="viridis", vmin=0, vmax=1)
        axes[0, j].set_title(f"offline |s|, coil {c}", fontsize=8)
    fig.colorbar(im, ax=axes[0, ncoils - 1], fraction=0.046)
    im = axes[0, ncoils].imshow(off.abs().pow(2).sum(0).sqrt().cpu(), cmap="gray", vmin=0, vmax=1.2)
    axes[0, ncoils].set_title("RSS |s| offline", fontsize=8)
    fig.colorbar(im, ax=axes[0, ncoils], fraction=0.046)
    for r, n in enumerate(others, start=1):
        for j, c in enumerate(coils):
            im = axes[r, j].imshow((maps[n][c].abs() - off[c].abs()).cpu(), cmap="RdBu_r",
                                   vmin=-0.3, vmax=0.3)
            axes[r, j].set_title(f"|s| {n} - offline, coil {c}", fontsize=8)
        fig.colorbar(im, ax=axes[r, ncoils - 1], fraction=0.046)
        im = axes[r, ncoils].imshow((maps[n].abs() - off.abs()).pow(2).sum(0).sqrt().cpu(),
                                    cmap="magma", vmin=0, vmax=0.5)
        axes[r, ncoils].set_title(f"RSS_c | |s_{n}| - |s_off| |", fontsize=8)
        fig.colorbar(im, ax=axes[r, ncoils], fraction=0.046)
    for a in axes[:, ncoils]:
        a.contour(fg.cpu().float(), levels=[0.5], colors="c", linewidths=0.4)
    for a in axes.flat:
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle(title + "  (cyan: foreground)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=85)
    plt.close(fig)


def fig_sense(path, title, x, fg, st):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ref = x["offline"].abs()
    vmax = float(ref[fg].quantile(0.99))
    r = 0.1 * vmax
    others = [n for n in x if n != "offline"]
    fig, axes = plt.subplots(1, 1 + len(others), figsize=(4 * (1 + len(others)), 5.2))
    im = axes[0].imshow(ref.cpu(), cmap="gray", vmin=0, vmax=vmax)
    axes[0].set_title("|x| offline maps (reference)", fontsize=9)
    fig.colorbar(im, ax=axes[0], fraction=0.046)
    for a, n in zip(axes[1:], others):
        im = a.imshow((x[n].abs() - ref).cpu(), cmap="RdBu_r", vmin=-r, vmax=r)
        a.set_title(f"|x_{n}| - |x_off|  (±10% peak)\nfg NRMSE {st[n]['sense_nrmse_fg']:.4f}, "
                    f"PSNR {st[n]['sense_psnr_fg']:.1f} dB", fontsize=9)
        fig.colorbar(im, ax=a, fraction=0.046)
    for a in axes:
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle(title + "  (SENSE combine of the fully sampled k-space)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=85)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="a guided-recon run's config.json")
    ap.add_argument("--contrast", default="pdfs", choices=("pdfs", "pd"))
    ap.add_argument("--split", default="val", choices=("train", "val"))
    ap.add_argument("--slices", default="12:25", help="slice range to draw from (start:end)")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--acs", type=int, default=48)
    ap.add_argument("--kernel-size", type=int, default=6)
    ap.add_argument("--sv", type=float, default=0.02, help="the second row-space threshold")
    ap.add_argument("--noise", type=float, default=None, help="default: cfg val_noise_std")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="results/smaps_acs48")
    args = ap.parse_args()
    dev = torch.device(args.device)

    cfg = json.load(open(args.config))
    d, mri = dict(cfg["data"][args.split]), cfg["mri"]
    d["start_slice"], d["end_slice"] = (int(v) for v in args.slices.split(":"))
    ds = PairedKneeDataset(**{k: d[k] for k in KEEP if k in d}, enumerate_slices=True)
    online_kws = dict(mri.get("online_smaps_kws") or {}, method=mri.get("online_smaps") or "espirit")
    sigma = float(cfg["training"].get("val_noise_std", 0.0) if args.noise is None else args.noise)
    print(f"{args.contrast}: online {online_kws}; acs{args.acs} k{args.kernel_size}; second "
          f"row-space threshold {args.sv:g}; noise {sigma:g}", flush=True)
    out_dir = os.path.join(args.out, args.contrast)
    os.makedirs(out_dir, exist_ok=True)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    rows = []
    for idx in pick_items(ds, args.n, args.seed):
        name, sl = ds.item_id(idx)
        k, ref_img, maps, lines = map_sets(ds, idx, mri, args.contrast, online_kws,
                                           (args.acs, args.kernel_size), args.sv, sigma, gen, dev)
        coils = ifftc(k)
        rss = coils.abs().pow(2).sum(0).sqrt()
        a = rss[None, None]
        fg = (a > otsu_threshold(a))[0, 0]
        x, st = stats(maps, coils, fg)
        if ref_img is not None:          # PDFS: the stored target is the offline SENSE combine
            st["target_check_nrmse"] = float((x["offline"] - ref_img).norm() / ref_img.norm())
        tag = f"{name}_sl{sl}"
        title = f"{args.contrast.upper()} {name} slice {sl} (online ACS: {lines} lines)"
        fig_maps(os.path.join(out_dir, f"{tag}_maps.png"), title, maps, fg)
        fig_sense(os.path.join(out_dir, f"{tag}_sense.png"), title, x, fg, st)
        rows.append(dict(volume=name, slice=int(sl), acs_lines=int(lines), **st))
        print(f"{tag}: " + "; ".join(
            f"{n} NRMSE {v['sense_nrmse_fg']:.4f} ({v['sense_psnr_fg']:.1f} dB) map {v['map_mag_diff_rss_fg_mean']:.4f}"
            for n, v in st.items() if isinstance(v, dict) and "sense_nrmse_fg" in v), flush=True)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(dict(config=args.config, contrast=args.contrast, online=online_kws,
                       offline={k: list(v) if isinstance(v, tuple) else v for k, v in OFFLINE.items()},
                       acs=args.acs, kernel_size=args.kernel_size, sv=args.sv, noise=sigma,
                       slices=rows), f, indent=2)
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
