"""
I2SB training loop for accelerated MRI reconstruction (task "i2sb_recon").

The fastMRI recon loader's batch (kspace, smaps, image, mask, pad_hw) is turned into a bridge pair
ON THE DEVICE, exactly as training/recon.py builds its measurement -- the undersampling mask and
the noise are drawn per step, so x1 cannot come from the loader:

    y, sigma_n   <- prepare_measurement(image, kspace, mask, smaps)     (recon.py's measurement)
    E            =  Mask @ FFT2D @ Sense(smaps)
    x0           =  the fully-sampled target, in E's phase convention (`x0_source`, below)
    x1           =  E^H y                       the bridge start (sb.i2sb_recon.bridge_start)
    step ~ U{0..n-1},  x_t = forward_sample(step, x0, x1)
    x0_hat       =  net(x_t, sigma=std_fwd, x1=x1, y=y, E=E, sigma_n=sigma_n)
    loss         =  loss_fn(x0, x0_hat)         (optionally t-weighted, see i2sb._bridge_loss)

Everything after the measurement is train_i2sb's skeleton: epochs of steps_per_epoch optimizer
steps, gradient accumulation, EMA (validation uses the average) and averaged-loss backtracking.

CHECKPOINTS ARE WRITTEN ONLY AT VALIDATION (every val_every_epochs, and after the last epoch):

    net.ckpt          the LATEST state: live weights, optimizer, scheduler and the EMA -- what a
                      requeue resumes from and a backtrack restores. Sample from its EMA
                      (load_sampling_weights does that); best_val_loss holds THIS validation's -PSNR
    net_bestval.ckpt  the best validation PSNR so far, averaged (EMA) weights

Nothing is kept for the best TRAIN loss: for a bridge regressor (one random step per sample) it is
a poor proxy for the sampled reconstruction, and saving net.ckpt + net_ema.ckpt on every improving
epoch was a full write every ~80 s early in training -- the writes bigpurple's scratch kept
refusing (ENOSPC, 2026-11-10). A non-finite loss before the first validation has no checkpoint to
backtrack to and stops the run.

The measurement settings (cfg["mri"], and noise_std / val_noise_std / val_seed) mean the same as
in train_recon, so an i2sb_recon run and a one-shot recon run on the same config blocks see the
same masks, noise and organ mask, and their numbers share a table.

THE TARGET MUST SHARE THE OPERATOR'S PHASE CONVENTION (`x0_source`, cfg["i2sb"]). Under the
measured protocol (kspace_type "measurement_awgn" + online_smaps), E is built from maps estimated
from THIS measurement's ACS, while the loader's stored `image` is the combination under the
OFFLINE maps. ESPIRiT fixes each map set's phase only up to its own per-pixel reference, and the
two disagree on some slices: on a local brain volume, |image| matched the online-map combination
exactly but its phase was off by -1.8 rad on average (std ~1 rad, spatially varying) on 3 of 8
slices. A magnitude-loss one-shot net never sees that; a COMPLEX bridge would be asked to
transport x1 into an arbitrary phase convention it cannot infer from y. So:

    "operator"  (default) x0 = S_online^H F^-1 kspace when the operator's maps are online
                estimates, i.e. the fully-sampled image E's own maps produce; otherwise
                (simulated k-space, where the measurement IS built from `image`) x0 = image
    "stored"    x0 = image always (reproduces the mismatch; for comparison only)

METRICS are always taken on the MAGNITUDE against the stored `image` -- the ground truth the
one-shot grid is scored on -- which "operator" leaves unchanged wherever the offline maps have
support (their |.| agree there; outside it the stored image is exactly 0).

CROP TO BATCH (`crop`, `crop_batch`, cfg["training"]; off by default). Volumes differ in matrix
size, so the loader serves one slice and every slice is measured on its own grid. A PURELY
IMAGE-DOMAIN regressor (one that never reads y or E: `image_domain_only`, e.g. SBReconUnet) does not
need that grid, so each measured slice's image-domain tensors (x0, x1, guide, gt, organ mask) are
CENTER-CROPPED to `crop` and `crop_batch` slices are stacked into one batch per step -- as
training/contrast_transfer.py does. The crop drops the empty readout oversampling, so every slice's
loss is an average over anatomy rather than over a FOV that is half background. kappa (tau_scale)
is taken from each slice's FULL x1, so the bridge noise is what the uncropped sampler injects.
Validation and sampling stay on the full grid (the sampler needs E); the net is fully convolutional.

OFFLINE PAIRS (`train_pairs`, cfg["i2sb"]; "measured" by default). An image-domain regressor never
reads y or E: of the measurement it uses only the two images the coil maps define, and those are
the same every time a slice comes back (a fully sampled guide; the target's ACS is the mask's fixed
centre block). So "offline" builds the pair WITHOUT a measurement or any online ESPIRiT, from the
loader's offline PDFS maps (data target "sense") applied to BOTH scans, each rotated by the phase
of its own low-resolution image -- the same `phase_correct_maps` the online maps use:

    x0 = S'^H F^-1 k_PDFS,   S' = phase_correct_maps(S_PDFS, F^-1(cm k_PDFS))
    x1 = S''^H F^-1 k_PD,    S'' = phase_correct_maps(S_PDFS, F^-1(cm k_PD))

with cm the test mask's centre block (resolve_acs_lines: center_frac / acs_lines, box window). The
rotation removes each ESPIRiT run's map-phase convention exactly and each scan's smooth object phase,
so both images come out near-real and aligned with each other. For training and testing to agree,
the operator's online maps must be phase-corrected too (mri.online_smaps_kws.phase_correct, which is
enforced): then E, validation and the sampler work in the same convention as the training pairs.
At test time `_measure` rotates the guide by ITS OWN centre block as well: with guide_maps
"operator" the operator's maps carry the TARGET's low-res phase, which would put the inter-scan
phase back into x1 (79 deg RMS on the test phantom, 2026-11-23; `_phase_corrected_image`).
Measurement noise does not enter the pair; validation still measures (the sampler needs y and E).

TRAINING-TIME DATA CONSISTENCY (`train_dc_iters`, `train_dc_lam`, cfg["i2sb"]; 0 = off, 2026-11-25):
the loss scores the prediction AFTER the sampler's CG step, x0_dc = argmin ||y - E x||^2 +
lam ||x - x0_hat||^2 (cg_data_consistency's problem, `train_dc_iters` CG iterations from x0_hat),
instead of x0_hat itself. The CG step enters training, so the net is fit to what the sampler
actually uses -- not to a prediction the CG then corrects (and can hallucinate from) at test time.
Backprop runs through the solve IMPLICITLY (solvers/cg.py::tcg(implicit=True)): the gradient of a
CG solve is another CG solve, d x0_dc / d x0_hat = lam (E^H E + lam I)^{-1}, O(1) memory: per
eigen-direction of E^H E (eigenvalue s in [0, 1] for unit-norm maps), x0_dc keeps lam / (s + lam)
of the prediction and takes the rest from the data -- all of it on the null space of E. With a
tiny lam (I2SB-Recon's 7e-5) the step is a near-hard DC and the loss supervises only what the data
cannot fix; at the configs' lam = 2 (I2SB_DC) it is a soft blend, at least 2/3 prediction even on
fully measured directions, and well conditioned (7 iterations converge, so the implicit gradient
is the exact one). Needs y and E: the measured pairs
have them, and the offline pairs build them (`_offline_pair` with a mask: y = M (k + noise), E
under the same phase-corrected offline maps as x0). Cropped to batch, each slice's crop is pasted
back on its own full grid (zeros around it), solved there, and cropped again. Single-pass
validation applies the same step; full_recon's sampler uses `dc_iters` / `dc_lam` (the generator
sets them equal to these).

Validation (`val_mode`, cfg["i2sb"]):
    "single_pass"   one bridge step per slice, one forward -- the training objective. The step
                    is random, or `val_step` for every slice (negative counts from the end, so
                    -1 is the top training step: on the 1000-step grid x_t = 0.999 x1 + 0.001 x0
                    + a little bridge noise, the closest the grid gets to t = 1 -- in effect
                    the net's one-shot E[x0 | x1])
    "full_recon"    the full `val_nfe`-step reverse sampler, i.e. the reconstruction itself
Both log val/zf_* (the zero-filled x1 scored the same way) as the floor to beat.
"""

import contextlib
import math
import os
import time

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from operators import Mask, FFT2D, Sense
from operators.fourier import ifftc
from physics.mask import get_mask_cached as get_mask, resolve_acs_lines
from sb.base import build_schedule, n_steps, forward_sample, forward_std
from sb.i2sb_recon import (DC_LAM, TAU_SCALES, X1_SOURCES, bridge_noise_scale, bridge_start,
                           needs_guide_image,
                           cg_data_consistency, online_support,
                           predict_x0_recon, i2sb_recon_sample)
from training.common import (EMA, POSTFIX_EVERY, apply_loss_mask, embed_for_net, get_lr,
                             load_ckpt, prepare_measurement, save_ckpt)
from training.common import backtrack as do_backtrack, resync_schedule
from training.i2sb import _bridge_loss
from training.losses import LOSS_REGISTRY
from training.metrics import compute_metrics
from training.recon import (MAX_SKIPPED_FRACTION, _check_paired, _ckpt_field, _guide, _unpack,
                            _wants_guide,
                            guide_display,
                            operator_maps, undersample_guide)
from visualization.image import recon_panel
from visualization.params import get_param_logs
from visualization.wandb_image import wandb_image


BESTVAL_CKPT = "net_bestval.ckpt"
LATEST_CKPT = "net.ckpt"            # the latest state, every validation (sample from its EMA)
X0_SOURCES = ("operator", "stored")
GUIDE_MAPS = ("operator", "own")    # x1_source "guide": which coil maps combine the side scan
TRAIN_PAIRS = ("measured", "offline")   # how a TRAINING pair is built; see "OFFLINE PAIRS"
LOSS_TARGETS = ("x0", "eps")


def _measure(batch, net, device, *, R, acs_lines, mask_dist, mask_offset, center_frac,
             adjust_accel, kspace_type, noise_std, noise_dist, online_smaps, online_smaps_kws,
             x1_source, x0_source="operator", guide_R=1, guide_acs_lines=0,
             guide_mask_dist="uniform", guide_offset=0, guide_maps="operator", generator=None):
    """One recon batch -> (x0, x1, y, E, sigma_n, organ_mask, gt, guide), all on `device`.

    x0 is the bridge target (see `x0_source` in the module docstring); gt is the stored image,
    the ground truth metrics are scored against. guide is what the net takes from a paired
    loader's side k-space (training/recon.py::_guide: undersampled per guide_R, routed by the
    net's guide_domain), or None."""
    kspace, smaps, image, organ_mask, pad_hw, side = _unpack(batch)
    if side is not None:
        _check_paired(net, kspace_type, online_smaps)
    kspace = kspace.to(device, non_blocking=True)
    smaps = smaps.to(device, non_blocking=True)
    image = image.to(device, non_blocking=True)
    organ_mask = organ_mask.to(device, non_blocking=True)

    mask = get_mask(image, R=R, acs_lines=acs_lines, mode=mask_dist, offset=mask_offset,
                    center_frac=center_frac, adjust_accel=adjust_accel)
    y, sigma_n, extra = prepare_measurement(
        image=image, kspace=kspace, mask=mask, smaps=smaps,
        kspace_type=kspace_type, noise_std=noise_std, noise_dist=noise_dist,
        whiten_kspace=False, generator=generator,
        online_smaps=online_smaps,
        online_smaps_kws=dict(online_smaps_kws or {},
                              acs_lines=resolve_acs_lines(image.shape[-1], acs_lines,
                                                          center_frac)),
        need_smaps=getattr(net, "uses_operator_smaps", True),
    )
    E = Mask(mask) @ FFT2D() @ Sense(extra["smaps"])
    # The bridge lives on the measured grid. A net that needs a larger one (pad_stride > 1)
    # would have to embed x_t and x1 too; refuse it here rather than mix grids.
    E, T = embed_for_net(net, E, image, pad_hw)
    if not T.is_identity:
        raise NotImplementedError(
            f"{type(net).__name__} needs the image-domain embedding (pad_stride="
            f"{getattr(net, 'pad_stride', 1)}); bridge regressors run on the measured grid. "
            f"Set data.*.pad_multiple to 1.")
    guide_img = None
    if guide_offset == "random" and float(guide_R) > 1:
        # ONE line phase for this batch, shared by the bridge start and the net's guide below
        guide_offset = int(torch.randint(int(round(float(guide_R))), (1,), generator=generator,
                                         device=generator.device if generator else "cpu"))
    if needs_guide_image(x1_source):
        # the side scan as an IMAGE on the measured grid (the "guide" start, and the image the
        # "hybrid" starts fill E's null space from), whatever domain the net takes its
        # guide in: same undersampling (and offset) as the net's guide, the operator's maps
        if side is None:
            raise ValueError(f"x1_source={x1_source!r} needs a paired loader (side k-space)")
        if isinstance(side, dict):
            raise ValueError(f"x1_source={x1_source!r} starts the bridge from ONE side slice; set "
                             "data.*.guide_slices to 1")
        g = undersample_guide(side.to(device, non_blocking=True), guide_R, guide_acs_lines,
                              guide_mask_dist, guide_offset)
        if guide_maps == "own":
            # the side scan's OWN coil maps, estimated online from its own centre with the
            # operator's ESPIRiT settings -- I2SB-Inversion's x1 is the T1 image combined with
            # T1's maps (sample.py image_from_kspace(t1_kspace, t1_maps)), not the target's
            from physics.online_smaps import online_smaps as _online_smaps
            gmask = (g != 0).any(dim=1, keepdim=True).any(dim=2, keepdim=True).to(g.real.dtype)
            gmaps = _online_smaps(
                g, gmask, method=online_smaps or "espirit",
                **dict(online_smaps_kws or {},
                       acs_lines=resolve_acs_lines(g.shape[-1], acs_lines, center_frac)))
            guide_img = Sense(gmaps).adjoint(ifftc(g))
        elif guide_maps == "operator":
            if (online_smaps_kws or {}).get("phase_correct") and float(guide_R) == 1:
                # E's maps are phase-corrected by the TARGET's centre block. Rotate them by the
                # GUIDE's own instead, so the guide loses ITS low-res phase -- what the offline
                # training pairs give it, and what "own" maps with phase_correct give it too
                guide_img = _phase_corrected_image(extra["smaps"], g, acs_lines=acs_lines,
                                                   center_frac=center_frac)
            else:
                guide_img = Sense(extra["smaps"]).adjoint(ifftc(g))
        else:
            raise ValueError(f"guide_maps {guide_maps!r} not in {GUIDE_MAPS}")
    x1 = bridge_start(y, E, x1_source, guide_image=guide_img)
    x0 = image
    if x0_source == "operator" and online_smaps and kspace_type != "simulated":
        x0 = Sense(extra["smaps"]).adjoint(ifftc(kspace))
    guide = _guide(net, side, extra["smaps"], T, device, guide_R, guide_acs_lines,
                   guide_mask_dist, guide_offset)
    return x0, x1, y, E, sigma_n, organ_mask, image, guide


def _phase_corrected_image(maps, k, *, acs_lines, center_frac):
    """The scan `k` combined under `maps` after `phase_correct_maps` with ITS OWN centre-block
    calibration image: |rho| e^{i(arg rho - arg rho_low)}, whatever per-pixel phase convention the
    maps came with (module docstring, "OFFLINE PAIRS"). The centre block is the test mask's:
    resolve_acs_lines' line count, box window, full readout -- as online_smaps' phase_correct."""
    from physics.online_smaps import center_mask, phase_correct_maps
    cm = center_mask(k, resolve_acs_lines(k.shape[-1], acs_lines, center_frac))
    return Sense(phase_correct_maps(maps, ifftc(k * cm))).adjoint(ifftc(k))


def _offline_pair(batch, device, *, acs_lines, center_frac, x1_source="guide", R=None,
                  mask_dist="uniform", mask_offset=0, adjust_accel=False, noise_std=0.0,
                  noise_dist="uniform", generator=None, net=None, fill_maps=False, **_):
    """One paired batch -> the "OFFLINE PAIRS" training pair, no ESPIRiT:
    (x0, x1, y, E, sigma_n, organ_mask, gt, None), shaped like `_measure`'s output.

    Both scans are combined under the loader's offline PDFS maps, each after
    `phase_correct_maps` with its own centre-block calibration image (module docstring). gt is the
    stored image, as `_measure` returns it (metrics read its magnitude).

    With `R` (a sampling mask, as `_measure` draws it) the pair also carries a MEASUREMENT under
    the same phase-corrected maps x0 is combined with: y = M (k + noise) (noise_std, as
    measurement_awgn) and E = M F S_pc -- for x1_source "adjoint" (x1 = E^H y), for the
    training-time CG step, and for a regressor that reads (y, E) itself (BridgeTGVN). Without it:
    y = E = None and sigma_n = 0 (x1_source "guide" only).

    `fill_maps`: E's maps get UNIT NORM at every pixel -- the offline maps (normalized) on their
    support, the measured coil images' own direction (c / ||c||) outside it. The offline maps are
    exactly 0 outside the support (ESPIRiT eig 0.9), which a net that reads E can choke on:
    TGVN's trust projector solves S^H (I + M / delta^2) S x = b, singular where S = 0 while b
    (x_t - H(w): bridge noise everywhere) is not, so its CG divides by ~0 and the iterate explodes
    (2026-11-30: x0_hat ~1e3 after two untrained cascades, NaN -> the NormUnet Cholesky in
    training). Unit-norm maps everywhere are what TGVN assumes and what the online maps
    (thresh_eig 0) give at validation. x0 stays the offline SENSE image (0 outside the support);
    the support-masked loss never looks there.

    `net`, a regressor that takes a guide (training/recon.py::_wants_guide): its guide is built
    from the fully-sampled side scan as at validation (training/recon.py::_guide, guide_R 1, under
    E's maps) -- for a k-space guide (TGVN), the side k-space itself."""
    kspace, smaps, image, organ_mask, _, side = _unpack(batch)
    if side is None or isinstance(side, dict):
        raise ValueError("train_pairs='offline' needs a paired loader with ONE guide slice "
                         "(data name 'fastmri_paired', guide_slices 1)")
    k, S, g = kspace.to(device), smaps.to(device), side.to(device)
    if bool((S.abs().flatten(1).std(dim=1) == 0).any()):
        raise ValueError("train_pairs='offline' needs the offline coil maps, but the loader served "
                         "flat placeholder maps: set the data target to 'sense' (smap_root)")
    kw = dict(acs_lines=acs_lines, center_frac=center_frac)
    x0 = _phase_corrected_image(S, k, **kw)
    y = E = None
    sigma_n = torch.zeros(x0.shape[0], device=device)
    if R is not None:
        from operators.noise import kspace_awgn
        from physics.online_smaps import center_mask, phase_correct_maps
        cm = center_mask(k, resolve_acs_lines(k.shape[-1], acs_lines, center_frac))
        S_pc = phase_correct_maps(S, ifftc(k * cm))            # x0 = S_pc^H F^-1 k, as above
        mask = get_mask(x0, R=R, acs_lines=acs_lines, mode=mask_dist, offset=mask_offset,
                        center_frac=center_frac, adjust_accel=adjust_accel)
        y, sigma_n = kspace_awgn(k, mask, noise_std, noise_dist, generator=generator)
        S_op = S_pc
        if fill_maps:
            c = ifftc(k)
            nrm = S_pc.abs().pow(2).sum(dim=1, keepdim=True).sqrt()
            cn = c.abs().pow(2).sum(dim=1, keepdim=True).sqrt()
            fill = torch.where(cn > 0, c / cn.clamp_min(1e-30),
                               torch.full_like(c, c.shape[1] ** -0.5))
            S_op = torch.where(nrm > 0, S_pc / nrm.clamp_min(1e-30), fill)
        # a fixed std comes back as a plain number: one per sample either way
        sigma_n = torch.as_tensor(sigma_n, dtype=x0.real.dtype, device=x0.device).reshape(-1)
        sigma_n = sigma_n.expand(x0.shape[0]) if sigma_n.numel() == 1 else sigma_n
        E = Mask(mask) @ FFT2D() @ Sense(S_op)
    if x1_source == "guide":
        x1 = _phase_corrected_image(S, g, **kw)
    elif x1_source == "adjoint" or x1_source.startswith("hybrid"):
        if E is None:
            raise ValueError(f"offline pairs with x1_source {x1_source!r} need a measurement (R)")
        # the hybrid fills E's null space from the guide image in the pair's own convention
        # (phase-corrected by its own centre block, as the "guide" start)
        x1 = bridge_start(y, E, x1_source,
                          guide_image=(_phase_corrected_image(S, g, **kw)
                                       if needs_guide_image(x1_source) else None))
    else:
        raise ValueError(f"offline pairs start from 'guide', 'adjoint' or a hybrid, not "
                         f"{x1_source!r}")
    guide = None
    if net is not None and _wants_guide(net):
        if E is None:
            raise ValueError("a guided regressor on offline pairs needs the measurement (R)")
        _, T = embed_for_net(net, E, x0, None)
        guide = _guide(net, g, next(o.smaps for o in E.ops if hasattr(o, "smaps")), T, device,
                       1, 0, "uniform", 0)
    return (x0, x1, y, E, sigma_n, organ_mask.to(device), image.to(device), guide)


def _cat0(vs):
    """Concatenate per-slice tensors along the batch dim; 0-d values become (1,)."""
    return torch.cat([v.reshape(1) if v.dim() == 0 else v for v in vs], dim=0)


def _crop_stack(parts, crop, kappa_fn):
    """`_measure` outputs of several slices -> ONE image-domain batch (see "CROP TO BATCH").

    x0, x1, the guide, gt and the organ mask are centre-cropped to `crop` and stacked. y and E stay
    on each slice's own grid and cannot be stacked, so they come back None: only an
    `image_domain_only` net takes this path. kappa is each slice's own, from its FULL x1.
    dc: [(y, E, full x0)] per slice, for the training-time CG step (_train_dc): the UNCROPPED x0
    fills in around each crop there.
    -> (x0, x1, None, None, sigma_n, organ_mask, gt, guide, kappa, dc)"""
    from training.contrast_transfer import _center_crop
    x0, x1, ys, Es, sigma_n, organ, gt, guide = zip(*parts)
    dc = [(y_, E_, v) for y_, E_, v in zip(ys, Es, x0)]
    kap = [kappa_fn(v) for v in x1]
    kappa = None if all(k is None for k in kap) else _cat0(
        [torch.as_tensor(k, device=v.device).reshape(-1) for k, v in zip(kap, x1)])
    crop_cat = lambda vs: torch.cat([_center_crop(v, crop) for v in vs], dim=0)   # noqa: E731
    guide = None if all(g is None for g in guide) else crop_cat(guide)
    return (crop_cat(x0), crop_cat(x1), None, None, _cat0(sigma_n), crop_cat(organ),
            crop_cat(gt), guide, kappa, dc)


def _train_dc(pred, dc, crop, lam, iters):
    """The training-time CG step ("TRAINING-TIME DATA CONSISTENCY"): cg_data_consistency's
    problem solved by `iters` CG iterations from the prediction, differentiated implicitly.

    `dc` is [(y, E, full x0)]: one entry for the whole batch (no crop: pred is on E's grid), or
    one per slice (crop: each crop pasted at the centre of its slice's full TARGET x0, solved
    there, and cropped back).

    Why x0 around the crop, not zeros (fixed 2026-12-01): the solve runs on the full grid, where y
    holds the anatomy the crop cut off (368 -> 320 phase-encode columns on the knee). Zeros there
    disagree with y, and at R = 8 the CG step cannot tell a pixel from its aliases, so part of
    that disagreement was corrected INSIDE the crop: even a perfect prediction came out 1.4%
    (lam 2) to 3% (lam 0.1) wrong, and the net was trained to pre-compensate for content it never
    sees and that the full-grid sampler never has. With x0 around it, a perfect crop is a perfect
    full image -- DC's fixed point on consistent data --, as a perfect full prediction is at test
    time. x0 carries no gradient: only the crop is the net's."""
    from solvers.cg import tcg
    from training.contrast_transfer import _center_crop

    def solve(x, y, E):
        return tcg(lambda v: E.adjoint(E.forward(v)), float(lam), E.adjoint(y) + lam * x,
                   implicit=True, tol=0.0, max_iter=int(iters), x0=x, stop="rhs")

    if crop is None:
        (y, E, _), = dc
        return solve(pred, y, E)
    out = []
    for i, (y, E, x0_full) in enumerate(dc):
        p = pred[i:i + 1]
        H, W = x0_full.shape[-2:]
        h, w = p.shape[-2:]
        top, left = (H - h) // 2, (W - w) // 2                  # _center_crop's placement
        full = x0_full.detach().to(dtype=p.dtype, device=p.device).clone()
        full[..., top:top + h, left:left + w] = p
        out.append(_center_crop(solve(full, y, E), crop))
    return torch.cat(out, dim=0)


def train_i2sb_recon(
    net, opt, sched, device,
    train_loader,
    val_loader,
    wandb=None,
    start_epoch=0,
    # ---- generic loop (cfg["training"]) ----
    num_epochs=1000,
    steps_per_epoch=200,
    val_every_epochs=10,
    clip_grad=1.0,
    backtrack_thresh=None,           # None = backtrack on a non-finite loss only
    backtrack_factor=0.9,
    backtrack_count=0,
    best_loss=float("inf"),
    loss_type="complex-mse",         # complex, not magnitude: the bridge state carries phase
    loss_weight="uniform",           # per-sample t-weighting: "uniform" | "snr" | "t1"
    loss_weight_max=None,
    use_organ_mask=False,            # mask the loss AND the metrics/panel, as train_recon does
    metric_range=1.0,                # PSNR/SSIM data range: a number, or "gt_max" (per slice)
    accum_steps=1,
    crop=None,                       # (H, W): centre-crop the image-domain pair and stack
    crop_batch=1,                    # slices per step (needs crop); image-domain nets only, see
                                     # "CROP TO BATCH" in the module docstring
    dead_grad_alarm=None,            # stop the run when at least this fraction of the trainable
                                     # tensors gets EXACTLY zero gradient (checked on each epoch's
                                     # last step): a net cut off from its loss, as sbunet_inv was
                                     # (2026-11-20). None = off. train/grad_norm (pre-clip, mean and
                                     # max) and train/zero_grad_frac are logged either way
    dead_grad_after=1000,            # ... but only from this step on: ADM zero-initializes every
                                     # residual branch's output conv, so at the start most tensors
                                     # get exactly zero gradient until those convs move off zero
    ema_decay=None,
    ema_warmup=True,
    noise_std=(0.0, 0.01),           # measurement noise, as train_recon
    noise_dist="uniform",
    val_noise_std=None,
    val_seed=None,                   # fixes the val noise realization AND the single_pass steps
    val_slices=None,                 # fixed random subset of the val split; None = all of it
    residual_gain=4.0,
    # ---- measurement (cfg["mri"]) ----
    R=8,
    acs_lines=24,
    kspace_type="simulated",
    whiten_kspace=False,
    online_smaps=None,
    online_smaps_kws=None,
    mask_dist="uniform",
    mask_offset=0,
    center_frac=None,
    adjust_accel=False,
    val_kspace_type=None,
    guide_R=1,                       # paired data only: side-scan acceleration, 1 = fully
    guide_acs_lines=0,               # sampled; see training/recon.py::undersample_guide
    guide_mask_dist="uniform",
    # ---- I2SB method (cfg["i2sb"]) ----
    kind="brownian",
    tau=0.1,
    n_points=1000,
    beta_max=0.3,
    deterministic=False,
    posterior="ddpm",
    x1_source="adjoint",
    x0_source="operator",            # bridge target in E's phase convention; see module doc
    guide_maps="operator",           # x1_source "guide": "operator" (the target's maps) or "own"
                                     # (the side scan's own online ESPIRiT, I2SB-Inversion's x1)
    train_pairs="measured",          # "offline": training pairs from the offline maps, phase-
                                     # corrected, no measurement ("OFFLINE PAIRS"); image-domain
                                     # nets with the guide start only. Validation still measures
    loss_target="x0",                # "eps": I2SB(-Inversion)'s eps-matching MSE,
                                     # |(x0_hat - x0) / std_fwd|^2 -- for a net that predicts eps
    tau_scale="none",                # "x1_rms": each sample's tau follows its zero-filled
    tau_ref=None,                    # image's intensity, tau_i = tau * scale(x1_i) / tau_ref;
                                     # see sb/i2sb_recon.py::bridge_noise_scale
    val_mode="full_recon",
    val_nfe=20,
    val_step=None,                   # single_pass: None = a random step per slice (the training
                                     # objective); an int = that step for every slice, negative
                                     # from the end (-1: the top step, x_t ~ x1: in effect the
                                     # net's one-shot E[x0 | x1])
    dc_iters=0,                      # sampling-time CG data consistency on every x0_hat
    dc_lam=DC_LAM,                   # (I2SB-Recon, arXiv 2411.14269); full_recon val only, see
                                     # sb/i2sb_recon.py::cg_data_consistency. With dc_iters > 0
                                     # the val metrics are WITH it and val/nodc_* without it
    train_dc_iters=0,                # TRAINING-TIME DATA CONSISTENCY (module doc): score the
    train_dc_lam=DC_LAM,             # prediction after this CG step, implicit backprop; 0 = off
    support_thresh=None,             # full_recon val: a HARD SUPPORT on every x0 prediction, from
    support_state=False,             # the operator's own online ESPIRiT eigenvalues > thresh
                                     # (sb/i2sb_recon.py::online_support); support_state masks
                                     # the bridge state too. None = no support (as before)
    # ---- paths (cfg["paths"]) ----
    save_dir=None,
    ckpt=None,
    save_ckpt_fn=save_ckpt,
):
    net.to(device)
    net.train()

    if loss_type not in LOSS_REGISTRY:
        raise ValueError(f"loss_type {loss_type!r} not in LOSS_REGISTRY {sorted(LOSS_REGISTRY)}")
    loss_fn = LOSS_REGISTRY[loss_type]
    if whiten_kspace:
        raise NotImplementedError("i2sb_recon does not whiten: the bridge pair would have to "
                                  "be built in the whitened domain")
    if x0_source not in X0_SOURCES:
        raise ValueError(f"x0_source {x0_source!r} not in {X0_SOURCES}")
    if x1_source not in X1_SOURCES:
        raise ValueError(f"x1_source {x1_source!r} not in {X1_SOURCES}")
    if guide_maps not in GUIDE_MAPS:
        raise ValueError(f"guide_maps {guide_maps!r} not in {GUIDE_MAPS}")
    if loss_target not in LOSS_TARGETS:
        raise ValueError(f"loss_target {loss_target!r} not in {LOSS_TARGETS}")
    if loss_target == "eps" and loss_weight != "uniform":
        raise ValueError("loss_target='eps' already weights by 1/std_fwd^2; keep "
                         "loss_weight='uniform'")
    if tau_scale not in TAU_SCALES:
        raise ValueError(f"tau_scale {tau_scale!r} not in {TAU_SCALES}")
    if tau_scale != "none" and not (tau_ref and float(tau_ref) > 0):
        raise ValueError(f"tau_scale={tau_scale!r} needs tau_ref > 0, the median slice scale of "
                         f"the training data: run scripts/calibrate_recon_bridge.py")
    kappa_fn = lambda x1: bridge_noise_scale(x1, tau_scale, tau_ref)    # noqa: E731
    if val_mode not in ("single_pass", "full_recon"):
        raise ValueError(f"val_mode must be 'single_pass' or 'full_recon', got {val_mode!r}")
    if val_step is not None and val_mode != "single_pass":
        raise ValueError(f"val_step={val_step} is a single_pass setting; val_mode is {val_mode!r}")
    if accum_steps < 1:
        raise ValueError(f"accum_steps must be >= 1, got {accum_steps}")
    if int(crop_batch) < 1:
        raise ValueError(f"crop_batch must be >= 1, got {crop_batch}")
    if crop is None and int(crop_batch) != 1:
        raise ValueError("crop_batch > 1 stacks CROPPED slices; set crop (H, W) too")
    if crop is not None and not getattr(net, "image_domain_only", False):
        raise ValueError(f"crop needs a purely image-domain net (image_domain_only): "
                         f"{type(net).__name__} reads y / E on the measured grid")
    n_slices = int(crop_batch) if crop is not None else 1
    if train_pairs not in TRAIN_PAIRS:
        raise ValueError(f"train_pairs {train_pairs!r} not in {TRAIN_PAIRS}")
    if train_pairs == "offline":
        if getattr(net, "image_domain_only", False) and getattr(net, "guided", False):
            raise ValueError(f"train_pairs='offline': {type(net).__name__} is image-domain but "
                             f"takes a guide image -- not built on offline pairs")
        if x1_source not in ("guide", "adjoint", "hybrid", "hybrid_phase", "hybrid_ratio")                 or int(guide_R) != 1:
            raise ValueError("train_pairs='offline' builds x1 from the fully sampled guide, the "
                             "zero-filled measurement or their k-space hybrid: needs x1_source "
                             "'guide', 'adjoint' or 'hybrid*' and guide_R 1 (got "
                             f"{x1_source!r}, {guide_R})")
        if not (online_smaps and (online_smaps_kws or {}).get("phase_correct")):
            raise ValueError("train_pairs='offline' trains on phase-corrected pairs, so the "
                             "operator's online maps must be phase-corrected too "
                             "(mri.online_smaps_kws.phase_correct: true) -- otherwise validation "
                             "and sampling work in another phase convention")
    if dead_grad_alarm is not None and not 0.0 < float(dead_grad_alarm) <= 1.0:
        raise ValueError(f"dead_grad_alarm is a fraction in (0, 1], got {dead_grad_alarm}")
    if int(dc_iters) < 0 or float(dc_lam) < 0:
        raise ValueError(f"need dc_iters >= 0 and dc_lam >= 0, got {dc_iters}, {dc_lam}")
    if int(train_dc_iters) < 0 or not float(train_dc_lam) > 0:
        raise ValueError(f"need train_dc_iters >= 0 and train_dc_lam > 0, got {train_dc_iters}, "
                         f"{train_dc_lam}")
    if int(train_dc_iters) > 0:
        print(f"[i2sb_recon] training-time data consistency: {int(train_dc_iters)} CG iterations, "
              f"lam {float(train_dc_lam):g}, implicit backprop; the loss scores x0 after it")

    bridge = build_schedule(kind=kind, tau=tau, n_points=n_points, beta_max=beta_max,
                            device=device)
    interval = n_steps(bridge)
    if hasattr(net, "assert_schedule_matches"):
        net.assert_schedule_matches(bridge)

    meas = dict(R=R, acs_lines=acs_lines, mask_dist=mask_dist, mask_offset=mask_offset,
                center_frac=center_frac, adjust_accel=adjust_accel, noise_dist=noise_dist,
                online_smaps=online_smaps, online_smaps_kws=online_smaps_kws,
                x1_source=x1_source, x0_source=x0_source, guide_R=guide_R,
                guide_acs_lines=guide_acs_lines, guide_mask_dist=guide_mask_dist,
                guide_maps=guide_maps)

    ema = None
    if ema_decay:
        ema = EMA(net.parameters(), decay=float(ema_decay), use_num_updates=bool(ema_warmup))
        print(f"[i2sb_recon] EMA decay={float(ema_decay)} warmup={bool(ema_warmup)}")
    if accum_steps > 1:
        print(f"[i2sb_recon] gradient accumulation x{accum_steps}")

    os.makedirs(save_dir, exist_ok=True)
    ckpt_path = os.path.join(save_dir, LATEST_CKPT)
    bestval_path = os.path.join(save_dir, BESTVAL_CKPT)

    best_val_psnr = -float("inf")
    if start_epoch > 0:
        resume_from = ckpt if ckpt else ckpt_path
        if ema is not None and os.path.exists(resume_from):
            load_ckpt(resume_from, ema=ema, device=device)
            print(f"[i2sb_recon] resumed EMA from {resume_from} at {ema.num_updates} updates")
        if os.path.exists(bestval_path):
            v = _ckpt_field(bestval_path, "best_val_loss")
            if v is not None and math.isfinite(v):
                best_val_psnr = -float(v)            # stored negated: lower is better on disk

    if val_loader is not None and val_slices:
        from training.forward_op import fixed_val_subset
        n_full = len(val_loader.dataset)
        val_loader = fixed_val_subset(val_loader, int(val_slices),
                                      0 if val_seed is None else int(val_seed))
        print(f"[i2sb_recon] validating on a fixed subset: {len(val_loader.dataset)}/{n_full}")

    if backtrack_count:
        print(f"resuming at backtrack_count={backtrack_count}: LR -> "
              f"{resync_schedule(opt, sched, backtrack_count, backtrack_factor)}")

    train_iter = iter(train_loader)
    pbar = tqdm(total=num_epochs * steps_per_epoch, initial=start_epoch * steps_per_epoch,
                desc="I2SB-recon", dynamic_ncols=True)

    trainable = [p for p in net.parameters() if p.requires_grad]
    for epoch in range(start_epoch, num_epochs):
        net.train()
        running_loss, n_batches, n_skipped = 0.0, 0, 0
        gnorm_sum = torch.zeros((), device=device)
        gnorm_max = torch.zeros((), device=device)
        zero_frac = torch.zeros((), device=device)

        for _ in range(steps_per_epoch):
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(accum_steps):
                parts = []
                for _ in range(n_slices):
                    try:
                        batch = next(train_iter)
                    except StopIteration:
                        train_iter = iter(train_loader)
                        batch = next(train_iter)
                    # a measurement on the offline pair when anything reads it: the zero-filled
                    # start, the training-time CG step, or a net that takes y / E itself
                    offline_meas = (x1_source == "adjoint" or x1_source.startswith("hybrid")
                                    or int(train_dc_iters) > 0
                                    or not getattr(net, "image_domain_only", False))
                    parts.append(
                        _offline_pair(batch, device, acs_lines=acs_lines, center_frac=center_frac,
                                      x1_source=x1_source, noise_std=noise_std,
                                      noise_dist=noise_dist, mask_dist=mask_dist,
                                      mask_offset=mask_offset, adjust_accel=adjust_accel,
                                      R=R if offline_meas else None, net=net,
                                      fill_maps=not getattr(net, "image_domain_only", False))
                        if train_pairs == "offline" else _measure(
                            batch, net, device, kspace_type=kspace_type, noise_std=noise_std,
                            guide_offset="random", **meas))
                if crop is None:
                    x0, x1, y, E, sigma_n, organ_mask, gt, guide = parts[0]
                    kappa = kappa_fn(x1)
                    dc = [(y, E, x0)]
                else:
                    x0, x1, y, E, sigma_n, organ_mask, gt, guide, kappa, dc = _crop_stack(
                        parts, crop, kappa_fn)

                b = x0.shape[0]
                step = torch.randint(0, interval, (b,), device=device)
                x_t = forward_sample(bridge, step, x0, x1, deterministic=deterministic,
                                     noise_scale=kappa)
                std_fwd = forward_std(bridge, step, xdim=x0.shape[1:])
                pred = predict_x0_recon(net, x_t, std_fwd, x1=x1, y=y, E=E, sigma_n=sigma_n,
                                        guide=guide)
                if int(train_dc_iters) > 0:
                    pred = _train_dc(pred, dc, crop, float(train_dc_lam), int(train_dc_iters))
                if loss_target == "eps":
                    # eps_hat - eps = (x0 - x0_hat) / std_fwd: the eps-matching MSE, unweighted
                    # per sample (I2SB runner.py: F.mse_loss(pred, compute_label(step, x0, xt)))
                    loss = _bridge_loss(loss_fn, loss_type, x0 / std_fwd, pred / std_fwd,
                                        organ_mask, use_organ_mask, None, 1.0, std_fwd,
                                        "uniform")
                else:
                    loss = _bridge_loss(loss_fn, loss_type, x0, pred, organ_mask,
                                        use_organ_mask, None, 1.0, std_fwd, loss_weight,
                                        loss_weight_max=loss_weight_max)
                (loss / accum_steps).backward()
                step_loss = step_loss + loss.detach() / accum_steps

            # the gradient BEFORE clipping (clip_grad_norm_ returns it), kept on the device
            if clip_grad is not None:
                gnorm = nn.utils.clip_grad_norm_(trainable, clip_grad)
            else:
                gnorm = torch.linalg.vector_norm(torch.stack(
                    [torch.linalg.vector_norm(p.grad.detach()) for p in trainable
                     if p.grad is not None] or [torch.zeros((), device=device)]))
            gnorm_sum = gnorm_sum + gnorm.detach()
            gnorm_max = torch.maximum(gnorm_max, gnorm.detach())
            # A NON-FINITE step is not applied: one NaN gradient taken by Adam poisons every weight
            # and the next forward fails somewhere far from the cause (2026-11-30: BridgeTGVN's
            # NormUnet Cholesky). Dropped, counted, and fatal past MAX_SKIPPED_FRACTION of an
            # epoch, as training/recon.py. The step's single device sync.
            step_ok = bool(torch.isfinite(torch.as_tensor(step_loss)) & torch.isfinite(gnorm))
            if not step_ok:
                opt.zero_grad(set_to_none=True)
                n_skipped += 1
                if n_skipped > MAX_SKIPPED_FRACTION * steps_per_epoch:
                    raise RuntimeError(
                        f"[epoch {epoch}] {n_skipped} of {steps_per_epoch} steps had a non-finite "
                        f"loss or gradient (last: loss {float(step_loss):.3e}, grad norm "
                        f"{float(gnorm):.3e}); not applied -- stopping rather than training on.")
                if sched is not None and not isinstance(sched, ReduceLROnPlateau):
                    sched.step()
                pbar.update(1)
                continue
            if n_batches == steps_per_epoch - 1:
                # the epoch's last step: the share of tensors whose gradient is EXACTLY zero (or
                # absent). A healthy net has ~none; a trunk cut off from the loss has nearly all
                zero_frac = torch.stack(
                    [(p.grad.detach().abs().amax() == 0) if p.grad is not None
                     else torch.ones((), dtype=torch.bool, device=device)
                     for p in trainable]).float().mean()
            opt.step()
            if ema is not None:
                ema.update()
            if hasattr(net, "project"):
                net.project()
            if sched is not None and not isinstance(sched, ReduceLROnPlateau):
                sched.step()

            running_loss += step_loss
            n_batches += 1
            pbar.update(1)
            if n_batches % POSTFIX_EVERY == 0:
                pbar.set_postfix(loss=f"{loss.item():.3e}", epoch=epoch)

        global_step = (epoch + 1) * steps_per_epoch
        avg_loss = float(running_loss) / max(n_batches, 1)
        nonfinite = not math.isfinite(avg_loss)
        grad_stats = {"grad_norm": float(gnorm_sum) / max(n_batches, 1),
                      "grad_norm_max": float(gnorm_max), "zero_grad_frac": float(zero_frac)}
        if (dead_grad_alarm is not None and global_step >= int(dead_grad_after)
                and grad_stats["zero_grad_frac"] >= float(dead_grad_alarm)):
            raise RuntimeError(
                f"[epoch {epoch}, step {global_step}] {grad_stats['zero_grad_frac']:.0%} of the "
                f"trainable tensors got EXACTLY zero gradient (dead_grad_alarm "
                f"{dead_grad_alarm}): the network is cut off from the loss -- e.g. activations "
                f"overflowing a normalization -- and cannot recover. Stopping; pre-clip gradient "
                f"norm this epoch: mean {grad_stats['grad_norm']:.3e}, max "
                f"{grad_stats['grad_norm_max']:.3e}.")

        with torch.no_grad():
            x0_m, pred_m = apply_loss_mask(gt, pred, organ_mask, use_organ_mask)
            train_metrics = {k: float(v) for k, v in compute_metrics(
                x0_m.abs(), pred_m.abs(), data_range=metric_range,
                mask=organ_mask if use_organ_mask else None).items()}

        over = backtrack_thresh is not None and avg_loss > best_loss + backtrack_thresh
        if nonfinite or over:
            print(f"[epoch {epoch}] "
                  f"{'non-finite loss' if nonfinite else f'avg loss {avg_loss:.3e} > best {best_loss:.3e} + {backtrack_thresh}'}"
                  f" -- backtracking")
            if os.path.exists(ckpt_path) and math.isfinite(best_loss):
                backtrack_count, new_lr = do_backtrack(
                    ckpt_path, model=net, optimizer=opt, scheduler=sched, device=device,
                    backtrack_count=backtrack_count, backtrack_factor=backtrack_factor)
                print(f"backtrack #{backtrack_count} -> LR {new_lr}")
            else:
                raise RuntimeError(f"Backtrack at epoch {epoch} but no checkpoint yet (net.ckpt "
                                   f"is written at validation; best_loss={best_loss}).")
        elif avg_loss < best_loss:
            best_loss = avg_loss        # the backtrack bar; reaches disk with net.ckpt at validation

        if wandb and not nonfinite:
            wandb.log({"train/loss": avg_loss, "train/lr": get_lr(opt)[0], "train/epoch": epoch,
                       **{f"train/{k}": v for k, v in train_metrics.items()},
                       **{f"train/{k}": v for k, v in grad_stats.items()}}, step=global_step)
        elif not wandb:
            print({"epoch": epoch, "avg_loss": avg_loss, **train_metrics, **grad_stats})

        at_val = bool(val_every_epochs) and (epoch + 1) % val_every_epochs == 0
        if val_loader is not None and at_val:
            t_val = time.time()
            val_ctx = ema.average_parameters() if ema is not None else contextlib.nullcontext()
            with val_ctx:
                val = _validate(
                    net, bridge, val_loader, device, interval=interval, val_mode=val_mode,
                    val_nfe=val_nfe, val_step=val_step, val_seed=val_seed,
                    deterministic=deterministic,
                    posterior=posterior, loss_fn=loss_fn, loss_type=loss_type,
                    use_organ_mask=use_organ_mask, residual_gain=residual_gain,
                    kspace_type=val_kspace_type or kspace_type,
                    noise_std=noise_std if val_noise_std is None else val_noise_std,
                    meas=meas, kappa_fn=kappa_fn, dc_iters=int(dc_iters), dc_lam=float(dc_lam),
                    metric_range=metric_range, support_thresh=support_thresh,
                    support_state=bool(support_state), train_dc_iters=int(train_dc_iters),
                    train_dc_lam=float(train_dc_lam),
                    wandb=wandb, global_step=global_step, epoch=epoch)
                if save_ckpt_fn and math.isfinite(val["psnr"]) and val["psnr"] > best_val_psnr:
                    best_val_psnr = val["psnr"]
                    # under the EMA context, so this is the averaged net -- the one validated
                    save_ckpt_fn(bestval_path, model=net, step=global_step,
                                 backtrack_count=backtrack_count, best_loss=best_loss,
                                 best_val_loss=-best_val_psnr)
            print(f"[epoch {epoch}] validation ({val_mode}) took {time.time() - t_val:.0f}s: "
                  f"PSNR {val['psnr']:.2f} dB (zero-filled {val['zf_psnr']:.2f})")
            if isinstance(sched, ReduceLROnPlateau):
                sched.step(val["loss"])
        else:
            val = None

        if save_ckpt_fn and (at_val or epoch + 1 == num_epochs):
            # The LATEST state, whatever its score (i2sb val PSNR need not improve with training):
            # the resume / backtrack checkpoint. Outside the EMA context, so the weights are the
            # LIVE ones training continues from; the average rides along in ema_state_dict.
            save_ckpt_fn(ckpt_path, model=net, optimizer=opt, scheduler=sched, step=global_step,
                         backtrack_count=backtrack_count, best_loss=best_loss, ema=ema,
                         best_val_loss=None if val is None else -float(val["psnr"]))

    pbar.close()
    return net


def load_sampling_weights(net, path, device="cpu"):
    """Load the weights to SAMPLE from: a checkpoint's EMA when it carries one (net.ckpt: live
    weights + average -- validation scored the average), else its model weights (net_bestval.ckpt
    and older runs' net_ema / net_last already hold the average). -> the checkpoint dict."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    net.load_state_dict(ckpt["model_state_dict"])
    if ckpt.get("ema_state_dict") is not None:
        ema = EMA(net.parameters())
        ema.load_state_dict(ckpt["ema_state_dict"])
        ema.copy_to()
    return ckpt


@torch.no_grad()
def measurement_support(y, E, meas, thresh):
    """The hard support online_support() gives for this batch's measurement: the operator's own
    ESPIRiT settings (meas["online_smaps_kws"]) on its own mask and ACS."""
    if (meas.get("online_smaps") or "espirit") != "espirit":
        raise ValueError("support_thresh needs online_smaps='espirit' (an eigenvalue map)")
    mask = next(op.mask for op in E.ops if getattr(op, "OP_KIND", None) == "kspace_diag")
    acs = resolve_acs_lines(y.shape[-1], meas["acs_lines"], meas["center_frac"])
    return online_support(y, mask, acs, thresh, **(meas.get("online_smaps_kws") or {}))


@torch.no_grad()   # the one-step path (predict_x0_recon) is otherwise run with autograd on
def _validate(net, bridge, val_loader, device, *, val_seed, **kws):
    """-> mean {"loss", "psnr", "ssim", "nrmse", "zf_psnr", "zf_ssim", "zf_nrmse"} over the split.

    With `val_seed`, the bridge / sampler noise is seeded too (forward_sample and reverse_sample
    draw from the global RNG), inside fork_rng so the training stream is left where it was."""
    if val_seed is None:
        return _validate_pass(net, bridge, val_loader, device, gen=None, **kws)
    devices = [device] if torch.device(device).type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(int(val_seed))
        gen = torch.Generator(device=device).manual_seed(int(val_seed))
        return _validate_pass(net, bridge, val_loader, device, gen=gen, **kws)


def _validate_pass(net, bridge, val_loader, device, *, gen, interval, val_mode, val_nfe,
                   deterministic, val_step=None, posterior, loss_fn, loss_type, use_organ_mask, residual_gain,
                   kspace_type, noise_std, meas, kappa_fn, wandb, global_step, epoch,
                   dc_iters=0, dc_lam=DC_LAM, metric_range=1.0, support_thresh=None,
                   support_state=False, train_dc_iters=0, train_dc_lam=DC_LAM):
    net.eval()
    compare = val_mode == "full_recon" and dc_iters > 0
    keys = ("loss", "psnr", "ssim", "nrmse", "zf_psnr", "zf_ssim", "zf_nrmse")
    if compare:
        keys += ("nodc_psnr", "nodc_ssim", "nodc_nrmse")
    agg = {k: 0.0 for k in keys}
    n = 0
    last = None

    for batch in val_loader:
        x0, x1, y, E, sigma_n, organ_mask, gt, guide = _measure(
            batch, net, device, kspace_type=kspace_type, noise_std=noise_std, generator=gen,
            guide_offset=0, **meas)
        bs = x0.shape[0]
        if val_mode == "full_recon":
            sup = None if support_thresh is None else measurement_support(y, E, meas,
                                                                          support_thresh)
            sample = lambda dc: i2sb_recon_sample(                       # noqa: E731
                net, y, E, bridge, sigma_n=sigma_n, x1=x1, nfe=val_nfe,
                deterministic=deterministic, posterior=posterior, verbose=False, guide=guide,
                noise_scale=kappa_fn(x1), dc_iters=dc, dc_lam=dc_lam, support=sup,
                support_state=support_state)[0]
            if compare:                     # the plain sampler on the SAME noise draws
                devs = [device] if torch.device(device).type == "cuda" else []
                with torch.random.fork_rng(devices=devs):
                    nodc = sample(0)
            pred = sample(dc_iters)
            std_fwd = torch.zeros(bs, 1, 1, 1, device=device)
        else:
            if val_step is None:
                step = torch.randint(0, interval, (bs,), generator=gen, device=device)
            else:
                step = torch.full((bs,), int(val_step) % interval, dtype=torch.long, device=device)
            x_t = forward_sample(bridge, step, x0, x1, deterministic=deterministic,
                                 noise_scale=kappa_fn(x1))
            std_fwd = forward_std(bridge, step, xdim=x0.shape[1:])
            pred = predict_x0_recon(net, x_t, std_fwd, x1=x1, y=y, E=E, sigma_n=sigma_n,
                                    guide=guide)
            if train_dc_iters > 0:          # the step the net was trained through
                pred = cg_data_consistency(pred, y, E, train_dc_lam, train_dc_iters)
        # unweighted in both modes, so val/loss is comparable across loss_weight settings
        loss = _bridge_loss(loss_fn, loss_type, x0, pred, organ_mask, use_organ_mask,
                            None, 1.0, std_fwd, "uniform")

        mmask = organ_mask if use_organ_mask else None
        m = compute_metrics(gt.abs(), pred.abs(), mask=mmask, data_range=metric_range)
        mz = compute_metrics(gt.abs(), x1.abs(), mask=mmask, data_range=metric_range)
        if compare:
            mn = compute_metrics(gt.abs(), nodc.abs(), mask=mmask, data_range=metric_range)
            for k in ("psnr", "ssim", "nrmse"):
                agg[f"nodc_{k}"] += float(mn[k]) * bs
        agg["loss"] += float(loss) * bs
        for k in ("psnr", "ssim", "nrmse"):
            agg[k] += float(m[k]) * bs
            agg[f"zf_{k}"] += float(mz[k]) * bs
        n += bs
        last = (gt, pred, x1, mmask, sigma_n, guide, _unpack(batch)[5], operator_maps(E))

    mean = {k: v / max(n, 1) for k, v in agg.items()}

    if wandb and last is not None:
        x0, pred, x1, mmask, sigma_n, guide, side, maps = last
        img, rec, zf = (x0, pred, x1) if mmask is None else (x0 * mmask, pred * mmask, x1 * mmask)
        gtiles = guide_display(net, guide, side, meas.get("guide_R", 1), smaps=maps)
        gimgs = [(g if mmask is None else g * mmask)[:1] for _, g in gtiles]
        panel, pstats = recon_panel(img[:1], rec[:1], zero_filled=zf[:1], gain=residual_gain,
                                    guides=gimgs)
        dc = f", CG-DC {dc_iters} it lam={dc_lam:g}" if dc_iters > 0 else ""
        how = (f"I2SB recon, nfe={val_nfe}{dc}" if val_mode == "full_recon"
               else "single-pass x0_hat" + ("" if val_step is None
                                             else f" at step {int(val_step) % interval}"))
        caption = (f"epoch {epoch} | zero-filled x1 | {how} | ground truth | "
                   f"|residual| x{pstats['gain']:g}"
                   + "".join(f" | {lab} (own scale)" for lab, _ in gtiles)
                   + f"  (sigma_n={float(sigma_n.reshape(-1)[0]):.4f})")
        wandb.log({"val/recon_example": wandb_image(panel, caption=caption),
                   **{f"val/{k}": v for k, v in mean.items()}}, step=global_step)
        try:
            wandb.log(get_param_logs(net), step=global_step)
        except (AttributeError, NotImplementedError, AssertionError):
            pass
    elif not wandb:
        print(f"[VAL {val_mode}] " + " ".join(f"{k}={v:.4f}" for k, v in mean.items()))

    net.train()
    return mean
