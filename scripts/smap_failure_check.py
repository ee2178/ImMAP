#!/usr/bin/env python3
"""Coil-map quality per slice for a guided-recon comparison: how far each net's maps are from the
stored maps the reference was built with, on exactly the slices and measurement
scripts/dump_eval.py dumped. Built to test "the failures come from map estimation" for an
online-ESPIRiT net (GuideSplit, LGGS, ...) against TGVN with its own learned maps.

    python scripts/smap_failure_check.py \
        --runs trained_nets/guided_recon/knee/s4_noise-vlow_supp \
        --espirit-run guide_split_ms32_dualcdl_R8_g1 --learned-run tgvn_c6_ownmaps_R8_g1 \
        --n-volumes 20 --slices 12:25 --out results/smap_check_R8_g1.csv

Per (volume, slice), inside the anatomy (the stored maps' support, the metrics' organ mask):

  align_<maps>   mean over pixels of |s^H s_ref| / (|s| |s_ref|): 1 = the same coil profile up
                 to a per-pixel phase (which a magnitude metric cannot see), lower = a wrong one
  cg_<maps>      PSNR of Tikhonov CG-SENSE, (E^H E + lam I) x = E^H y, on the UNDERSAMPLED
                 measurement through those maps (lam --cg-lam, 100 iterations; the stored maps'
                 solve too): at R 8 a map error also leaves aliasing unresolved, which the
                 ceiling below cannot see. cg_stored - cg_<maps> is what the maps cost a linear
                 recon of this measurement.
  ceil_<maps>    the MAP CEILING: PSNR of |S^H y_full| / (S^H S) -- the FULLY SAMPLED coil images
                 combined with those maps -- against the reference. What the maps alone cost a
                 magnitude image, before any undersampling; the stored maps' own ceiling is
                 printed as a check (the reference is that image, so it is very high).

<maps>: "espirit" (the online maps the ESPIRiT run's operator used, from its own config), "learned"
(the learned run's sensitivity network on the same undersampled k-space). The measurement is the
dump's: the same volumes and slices, the noise generator seeded with --seed and drawn in the same
order, the ESPIRiT run's mask and protocol (the two runs share them; checked).
"""
import argparse
import csv
import json
import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "scripts")]

import datasets  # noqa: E402,F401  (registers the loaders)
from datasets.registry import build_loader  # noqa: E402
from dump_eval import load_run, parse_slices, resolve_volumes  # noqa: E402
from evaluation.metrics import psnr  # noqa: E402
from evaluation.tasks import val_kspace_type  # noqa: E402
from operators import FFT2D, Mask, Sense  # noqa: E402
from operators.fourier import ifftc  # noqa: E402
from solvers.cg import batched_cg  # noqa: E402
from physics.mask import get_mask_cached, resolve_acs_lines  # noqa: E402
from training.common import prepare_measurement  # noqa: E402
from training.recon import _unpack  # noqa: E402

SAME = ("R", "acs_lines", "center_frac", "mask_dist", "mask_offset", "adjust_accel")


def combine(coils, s):
    """S^H y / S^H S: the coil images combined with maps s (B, C, H, W)."""
    den = s.abs().pow(2).sum(1, keepdim=True)
    return (s.conj() * coils).sum(1, keepdim=True) / den.clamp_min(1e-12)


def alignment(s, ref, mask):
    num = (s.conj() * ref).sum(1, keepdim=True).abs()
    den = s.abs().pow(2).sum(1, keepdim=True).sqrt() * ref.abs().pow(2).sum(1, keepdim=True).sqrt()
    a = num / den.clamp_min(1e-12)
    return float(a[mask].mean())


def learned_maps(net, y):
    """The learned run's own map estimate on the undersampled k-space y (B, C, H, W)."""
    sens = getattr(getattr(net, "net", None), "sens_net", None)
    if sens is None:
        raise SystemExit(f"{type(net).__name__} has no sensitivity network (net.net.sens_net)")
    return torch.view_as_complex(sens(torch.view_as_real(y.resolve_conj().contiguous())).contiguous())


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", required=True)
    p.add_argument("--espirit-run", required=True)
    p.add_argument("--learned-run", required=True)
    p.add_argument("--ckpt", default="net_bestval.ckpt")
    p.add_argument("--slices", default="12:25")
    p.add_argument("--n-volumes", type=int, default=20)
    p.add_argument("--volumes", nargs="*")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--sigma", type=float, help="default: the ESPIRiT run's val_noise_std")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--cg-lam", type=float, default=1e-3,
                   help="CG-SENSE Tikhonov weight (mg_recon_dump's CG_SENSE_LAM)")
    p.add_argument("--cg-iters", type=int, default=100)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(os.path.join(a.runs, a.espirit_run, "config.json")) as f:
        cfg = json.load(f)                      # its measurement only; its net is not needed
    cfg_l, net_l, _, step_l = load_run(os.path.join(a.runs, a.learned_run), dev, a.ckpt)
    mri, mri_l = cfg["mri"], cfg_l["mri"]
    diff = {k: (mri.get(k), mri_l.get(k)) for k in SAME if mri.get(k) != mri_l.get(k)}
    if diff:
        raise SystemExit(f"the two runs measure differently: {diff}")
    if mri.get("online_smaps") != "espirit":
        print(f"[warn] {a.espirit_run} uses online_smaps={mri.get('online_smaps')!r}", flush=True)

    lo, hi = parse_slices(a.slices)
    vols = resolve_volumes(cfg["data"]["val"], a.volumes, a.n_volumes)
    val = dict(cfg["data"]["val"], enumerate_slices=True, start_slice=lo, end_slice=hi,
               volumes=vols, batch_size=1, num_workers=a.workers)
    loader = build_loader(val, shuffle=False, drop_last=False)
    ds = loader.dataset
    sigma = a.sigma if a.sigma is not None else float(cfg["training"].get("val_noise_std", 0.0))
    gen = torch.Generator(device=dev).manual_seed(int(a.seed))

    rows = []
    for i, batch in enumerate(loader):
        vol, sl = ds.item_id(i)
        kspace, smaps, image, organ, pad_hw, side = _unpack(batch)
        kspace, smaps, image = (t.to(dev) for t in (kspace, smaps, image))
        support = smaps.abs().sum(1, keepdim=True) > 0
        mask = get_mask_cached(image, R=mri["R"], acs_lines=mri.get("acs_lines"),
                               mode=mri.get("mask_dist", "uniform"),
                               offset=mri.get("mask_offset", 0),
                               center_frac=mri.get("center_frac"),
                               adjust_accel=mri.get("adjust_accel", False))
        y, _, extra = prepare_measurement(
            image=image, kspace=kspace, mask=mask, smaps=smaps,
            kspace_type=val_kspace_type(cfg), noise_std=sigma,
            noise_dist=cfg["training"].get("noise_dist", "uniform"),
            whiten_kspace=mri.get("whiten_kspace", False),
            online_smaps=mri.get("online_smaps"),
            online_smaps_kws=dict(mri.get("online_smaps_kws") or {},
                                  acs_lines=resolve_acs_lines(image.shape[-1], mri["acs_lines"],
                                                              mri.get("center_frac"))),
            need_smaps=True, generator=gen)
        coils = ifftc(kspace)                          # fully sampled, as measured
        maps = {"stored": smaps, "espirit": extra["smaps"], "learned": learned_maps(net_l, y)}
        gt = image.abs()
        row = dict(volume=vol, slice=int(sl))
        for k, s in maps.items():
            row[f"ceil_{k}"] = float(psnr(gt, combine(coils, s).abs(), mask=support).reshape(-1)[0])
            E = Mask(mask) @ FFT2D() @ Sense(s)
            x = batched_cg(lambda v, E=E: E.adjoint(E(v)) + a.cg_lam * v, E.adjoint(y),
                           tol=1e-6, max_iter=a.cg_iters)
            row[f"cg_{k}"] = float(psnr(gt, x.abs(), mask=support).reshape(-1)[0])
            if k != "stored":
                row[f"align_{k}"] = alignment(s, smaps, support)
        rows.append(row)
        if i % 20 == 0:
            print(f"[{i}] {vol}:{sl} " + " ".join(f"{k}={v:.4g}" for k, v in row.items()
                                                    if isinstance(v, float)), flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    import statistics as st
    for k in rows[0]:
        if k.startswith(("ceil_", "align_", "cg_")):
            v = [r[k] for r in rows]
            print(f"{k:16s} median {st.median(v):.4f}  min {min(v):.4f}", flush=True)
    print(f"wrote {len(rows)} slices -> {a.out} (learned run at step {step_l})", flush=True)


if __name__ == "__main__":
    main()
