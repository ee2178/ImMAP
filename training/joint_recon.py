"""
JOINT reconstruction of the target and an accelerated guide, task "joint_recon" (2026-11-18).

For nets that reconstruct BOTH contrasts (models/joint_lggs.py::JointLGGSNet): the forward returns
`(x_hat, {"guide_recon": g_hat})`, and both are supervised,

    loss = l(x_hat, x*) + guide_loss_weight * l(g_hat, g*)

with l the run's `loss_type` (the recon registry, e.g. magnitude-nl1-nl2), x* the stored target
image and g* the FULLY-SAMPLED guide coil-combined under the maps the net's guide operator uses, so
g_hat and g* share a coil combination. Supervising the guide keeps the guide branch an honest
reconstruction rather than a free latent.

THE GUIDE'S MAPS (`guide_smaps`, 2026-12-05). "target" (the first runs): the guide operator is the
target's with the guide's lines, the target's online maps. Those are calibrated on the PDFS ACS and
cannot represent all of the PD scan (1.5-15% of a slice's guide coil energy lay outside their span;
fat that PDFS suppresses is the likely cause): g* = S_t^H F^-1 y_g drops that energy, and an
undersampled guide folds it onto its alias positions, where the data term then puts bright spots
that no prior removes (a pure SENSE fit reproduces them; the same fit on consistent data does not).
"online": the guide gets an ACS block (mri.guide_acs_lines) and its OWN online maps from it, the
target's estimator and options, phase-aligned per pixel to the target's maps (`align_map_phase`)
so the two complex images keep one phase reference; E_g, g* and the zero-filled guide all use them.

The measurement is train_recon's exactly (training/recon.py): the target mask, measured k-space +
AWGN, online ESPIRiT maps, the image-domain embedding, and the guide undersampled per guide_R --
its line phase redrawn every step, `guide_val_offset` at validation (R_g / 2: complementary to
the target's lines).

GUIDE ONLY (`guide_only`, 2026-12-07): the first stage of the two-stage control. An UNGUIDED net
(e.g. LPDSNet) is trained to reconstruct the accelerated guide alone -- net(y_g, E_g, sigma=0) --
on exactly the joint runs' guide problem: the same guide sampling, its own online maps
(guide_smaps "online", required), the same g* and loss mask; the target is measured but not
reconstructed, and the loss is l(g_hat, g*) alone. The best checkpoint is by GUIDE val PSNR.
GuideSplitNet(guide_net=...) then runs it frozen as the guided net's guide.

Validation on a fixed subset: PSNR / SSIM of |x_hat| against the target AND of |g_hat| against
the full guide (val/guide_*), next to the zero-filled floors (val/zf_*, val/guide_zf_*). A step
whose loss or gradient is not finite is skipped (counted in train/skipped). Checkpoints at
validation only: net.ckpt (latest, resumable), net_bestval.ckpt (best TARGET val PSNR).
"""

import math
import os
import time

import torch

from operators import FFT2D, Mask, Sense
from physics.mask import resolve_acs_lines
from operators.fourier import ifftc
from training.common import (apply_loss_mask, embed_for_net, get_lr, prepare_measurement,
                             save_ckpt)
from training.cuda_graphs import StepGraphs, enabled as cuda_graphs_enabled
from training.forward_op import fixed_val_subset
from training.losses import LOSS_REGISTRY
from training.metrics import compute_metrics
from training.recon import _guide, _unpack, get_mask, undersample_guide
from visualization.image import recon_panel
from visualization.wandb_image import wandb_image

BESTVAL_CKPT = "net_bestval.ckpt"


def align_map_phase(maps, ref, eps=1e-12):
    """`maps` rotated per pixel onto `ref`'s phase convention: s <- s sgn(sum_c conj(s_c) ref_c).

    ESPIRiT fixes each map set's per-pixel phase by its own reference (the strongest coil,
    physics/smaps.py), and the guide's strongest coil need not be the target's. Where the two
    sets span the same coil profile this makes them agree, so the guide image keeps the target's
    phase reference (the latent couples the two complex images); where they are orthogonal
    (|sum| ~ 0) the maps are left as they are."""
    a = (maps.conj() * ref).sum(dim=1, keepdim=True)
    mag = a.abs()
    ph = torch.where(mag > eps, a / mag.clamp_min(eps), torch.ones_like(a))
    return maps * ph


def guide_maps(side_guide, ref_maps, *, guide_acs_lines, online_smaps, online_smaps_kws):
    """(maps_g, mask_g): the guide's OWN online maps from its sampled ACS block (the target's
    estimator and options, acs_lines = the guide's), phase-aligned to the target's maps, and its
    sampled lines as a (B, 1, H, W) mask."""
    from physics.online_smaps import online_smaps as estimate
    H = side_guide.shape[-2]
    cols = side_guide.abs().sum(dim=1, keepdim=True).sum(dim=-2, keepdim=True) > 0   # (B,1,1,W)
    mask_g = cols.to(side_guide.real.dtype).expand(-1, 1, H, -1)
    with torch.no_grad():
        maps = estimate(side_guide, mask_g, method=online_smaps or "espirit",
                        **dict(online_smaps_kws or {}, acs_lines=int(guide_acs_lines)))
    return align_map_phase(maps, ref_maps), mask_g


def _measure(batch, net, device, *, R, acs_lines, mask_dist, mask_offset, center_frac,
             adjust_accel, kspace_type, noise_std, noise_dist, online_smaps, online_smaps_kws,
             guide_R, guide_acs_lines, guide_mask_dist, guide_offset, guide_smaps="target",
             generator=None, guide_only=False, parts=None):
    """One batch -> (y, E, T, sigma_n, side_guide, x_star, g_star, x_zf, g_zf, organ_mask, E_g).

    guide_smaps "target": the guide shares the target's maps and the net builds its operator
    from the side k-space (E_g None). "online": the guide's own maps from its ACS block
    (`guide_maps`), E_g built here on them, and g*, g_zf combined with them too.

    `parts`: a dict to fill with the raw tensors E and E_g are built from ("mask", "maps",
    "mask_g", "maps_g") and the batch's "pad_hw" -- what a CUDA-graphed step rebuilds its
    operators from (training/cuda_graphs.py)."""
    kspace, smaps, image, organ, pad_hw, side = _unpack(batch)
    if side is None or isinstance(side, dict):
        raise ValueError("joint_recon needs a paired loader with ONE side slice (guide_slices 1)")
    kspace, smaps, image = (t.to(device, non_blocking=True) for t in (kspace, smaps, image))
    side = side.to(device, non_blocking=True)
    mask = get_mask(image, R=R, acs_lines=acs_lines, mode=mask_dist, offset=mask_offset,
                    center_frac=center_frac, adjust_accel=adjust_accel)
    y, sigma_n, extra = prepare_measurement(
        image=image, kspace=kspace, mask=mask, smaps=smaps, kspace_type=kspace_type,
        noise_std=noise_std, noise_dist=noise_dist, whiten_kspace=False, generator=generator,
        online_smaps=online_smaps,
        online_smaps_kws=dict(online_smaps_kws or {},
                              acs_lines=resolve_acs_lines(image.shape[-1], acs_lines,
                                                          center_frac)))
    maps = extra["smaps"]
    E0 = Mask(mask) @ FFT2D() @ Sense(maps)
    E, T = embed_for_net(net, E0, image, pad_hw)
    if guide_offset == "random" and float(guide_R) > 1:
        guide_offset = int(torch.randint(int(round(float(guide_R))), (1,), generator=generator,
                                         device=generator.device if generator else "cpu"))
    if guide_only:
        # the net is unguided (no `guide` input): the accelerated side k-space itself is its y
        side_guide = undersample_guide(side, guide_R, guide_acs_lines, guide_mask_dist,
                                       guide_offset)
    else:
        side_guide = _guide(net, side, maps, T, device, guide_R, guide_acs_lines,
                            guide_mask_dist, guide_offset)
    E_g = None
    if guide_smaps == "online":
        if side_guide.dim() != 4:
            raise ValueError("guide_smaps='online' needs one k-space guide (B, C, H, W)")
        if not int(guide_acs_lines or 0):
            raise ValueError("guide_smaps='online' calibrates on the guide's ACS block: set "
                             "mri.guide_acs_lines > 0")
        maps_g, mask_g = guide_maps(side_guide, maps, guide_acs_lines=guide_acs_lines,
                                    online_smaps=online_smaps, online_smaps_kws=online_smaps_kws)
        E_g, _ = embed_for_net(net, Mask(mask_g) @ FFT2D() @ Sense(maps_g), image, pad_hw)
    elif guide_smaps == "target":
        maps_g = maps
    else:
        raise ValueError(f"guide_smaps must be 'target' or 'online', got {guide_smaps!r}")
    g_star = Sense(maps_g).adjoint(ifftc(side))                # the full guide, the guide's maps
    g_zf = Sense(maps_g).adjoint(ifftc(side_guide)) if side_guide.dim() == 4 else None
    sigma = torch.as_tensor(sigma_n, device=device, dtype=torch.float32).reshape(-1, 1, 1, 1)
    organ = organ.to(device, non_blocking=True)
    if parts is not None:
        parts.update(mask=mask, maps=maps, pad_hw=pad_hw)
        if E_g is not None:
            parts.update(mask_g=mask_g, maps_g=maps_g)
    return y, E, T, sigma, side_guide, image, g_star, E0.adjoint(y), g_zf, organ, E_g


def _run_guide_only(net, T, sigma, side_guide, E_g):
    """(None, g_hat): an unguided net on the guide's measurement alone, at sigma 0 (no noise is
    added to the guide)."""
    g, _ = net(side_guide, E=E_g, sigma=torch.zeros_like(sigma))
    return None, T.forward(g)


def _run(net, y, E, T, sigma, side_guide, E_g=None, guide_only=False):
    if guide_only:
        return _run_guide_only(net, T, sigma, side_guide, E_g)
    kws = {} if E_g is None else {"E_g": E_g}           # the guide's own operator (guide_smaps)
    out, extra = net(y, E=E, sigma=sigma, guide=side_guide, **kws)
    if not isinstance(extra, dict) or "guide_recon" not in extra:
        raise ValueError(f"{type(net).__name__} returns no 'guide_recon': joint_recon needs a "
                         f"net that reconstructs the guide too (e.g. JointLGGS)")
    return T.forward(out), T.forward(extra["guide_recon"])


def train_joint_recon(
    net, opt, sched, device, train_loader, val_loader, wandb=None, start_epoch=0,
    # ---- loop (cfg["training"]) ----
    num_epochs=6000,
    steps_per_epoch=50,
    val_every_epochs=100,
    val_slices=None,
    guide_loss_weight=1.0,           # lambda_g on the guide reconstruction's loss
    loss_type="magnitude-nl1-nl2",
    clip_grad=None,
    noise_std=(0.0, 0.001),
    noise_dist="uniform",
    val_noise_std=0.0,
    val_seed=0,
    metric_range=1.0,                # PSNR/SSIM peak fixed at 1 (normalized data); "gt_max" per slice
    # the loader's coil-sensitivity support, as recon's SUPPORT_MASK protocol: the loss and the
    # val metrics of BOTH images on it (the guide is combined with the target's maps, so it
    # shares the support)
    use_organ_mask=False,
    backtrack_thresh=None,           # (train.py's resume contract; no backtracking here)
    backtrack_factor=0.9,
    backtrack_count=0,
    best_loss=float("inf"),
    # ---- measurement (cfg["mri"]) ----
    R=8, acs_lines=None, mask_dist="uniform", mask_offset=0, kspace_type="measurement_awgn",
    whiten_kspace=False, center_frac=None, adjust_accel=False, online_smaps="espirit",
    online_smaps_kws=None, val_kspace_type=None, guide_R=1, guide_acs_lines=0,
    guide_mask_dist="uniform", guide_val_offset=0,
    guide_smaps="target",            # "online": the guide's own maps from its ACS (_measure)
    guide_only=False,                # train an unguided net on the guide alone (module doc)
    # CUDA graphs (training/cuda_graphs.py): forward + losses + backward + clip replayed from one
    # graph per input shape. Same steps to fp roundoff; IMMAP_CUDA_GRAPHS=1|0 overrides.
    cuda_graphs=False,
    # ---- paths (cfg["paths"]) ----
    save_dir=None, ckpt=None, save_ckpt_fn=save_ckpt,
):
    if whiten_kspace:
        raise NotImplementedError("joint_recon does not whiten")
    if float(guide_loss_weight) < 0:
        raise ValueError(f"guide_loss_weight must be >= 0, got {guide_loss_weight}")
    loss_fn = LOSS_REGISTRY[loss_type]
    if guide_only and guide_smaps != "online":
        raise ValueError("guide_only trains on the guide's own operator: set mri.guide_smaps "
                         "'online' (and guide_acs_lines)")
    best_key = "guide_psnr" if guide_only else "psnr"
    net.to(device).train()
    print(f"[joint_recon] {type(net).__name__} -- "
          f"{sum(p.numel() for p in net.parameters())} parameters, guide R {guide_R}, "
          f"lambda_g {float(guide_loss_weight):g}, guide maps {guide_smaps}"
          + (" -- GUIDE ONLY" if guide_only else ""))
    meas = dict(R=R, acs_lines=acs_lines, mask_dist=mask_dist, mask_offset=mask_offset,
                center_frac=center_frac, adjust_accel=adjust_accel, noise_dist=noise_dist,
                online_smaps=online_smaps, online_smaps_kws=online_smaps_kws, guide_R=guide_R,
                guide_acs_lines=guide_acs_lines, guide_mask_dist=guide_mask_dist,
                guide_smaps=guide_smaps, guide_only=guide_only)
    os.makedirs(save_dir, exist_ok=True)
    ckpt_path = os.path.join(save_dir, "net.ckpt")
    bestval_path = os.path.join(save_dir, BESTVAL_CKPT)
    best_val_psnr = -float("inf")
    if start_epoch > 0 and os.path.exists(bestval_path):
        v = torch.load(bestval_path, map_location="cpu", weights_only=False).get("best_val_loss")
        if v is not None and math.isfinite(v):
            best_val_psnr = -float(v)
    if val_loader is not None and val_slices:
        val_loader = fixed_val_subset(val_loader, int(val_slices), int(val_seed or 0))

    graphs = None
    if cuda_graphs_enabled(cuda_graphs, device):
        graphs = StepGraphs(net, clip_grad)
        print("[joint_recon] CUDA graphs: ON (one graph per input shape)")

    def graphed_step(y, sigma, sg, x_star, g_star, organ, parts):
        """This step through `graphs` -> (loss, l_t, l_g, grad_norm), or None to run it eagerly."""
        pad_hw = parts.get("pad_hw")
        pad = None if pad_hw is None else tuple(torch.as_tensor(pad_hw).reshape(-1).tolist())
        inputs = dict(y=y, sigma=sigma, side=sg, x_star=x_star, g_star=g_star, organ=organ,
                      mask=parts["mask"], maps=parts["maps"])
        if "maps_g" in parts:
            inputs.update(mask_g=parts["mask_g"], maps_g=parts["maps_g"])
        if any(v is None or not torch.is_tensor(v) for v in inputs.values()):
            return None
        key = (tuple(y.shape), tuple(sg.shape), pad, "maps_g" in inputs)

        def fn(t):
            E, T = embed_for_net(net, Mask(t["mask"]) @ FFT2D() @ Sense(t["maps"]),
                                 t["x_star"], pad_hw)
            E_g = None
            if "maps_g" in t:
                E_g, _ = embed_for_net(net, Mask(t["mask_g"]) @ FFT2D() @ Sense(t["maps_g"]),
                                       t["x_star"], pad_hw)
            x_hat, g_hat = _run(net, t["y"], E, T, t["sigma"], t["side"], E_g, guide_only)
            l_g = loss_fn(*apply_loss_mask(t["g_star"], g_hat, t["organ"], use_organ_mask),
                          t["sigma"])
            if guide_only:
                l_t, loss = torch.zeros_like(l_g), l_g
            else:
                l_t = loss_fn(*apply_loss_mask(t["x_star"], x_hat, t["organ"], use_organ_mask),
                              t["sigma"])
                loss = l_t + float(guide_loss_weight) * l_g
            return {"loss": loss, "l_t": l_t, "l_g": l_g}

        out = graphs(key, inputs, fn)
        return None if out is None else (out["loss"], out["l_t"], out["l_g"], out["grad_norm"])

    train_iter = iter(train_loader)
    for epoch in range(start_epoch, num_epochs):
        net.train()
        run = dict(loss=0.0, target=0.0, guide=0.0)
        n_ok, n_skip, t0 = 0, 0, time.time()
        for _ in range(steps_per_epoch):
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                batch = next(train_iter)
            parts = {} if graphs is not None else None
            y, E, T, sigma, sg, x_star, g_star, _, _, organ, E_g = _measure(
                batch, net, device, kspace_type=kspace_type, noise_std=noise_std,
                guide_offset="random", parts=parts, **meas)
            res = None if graphs is None else graphed_step(y, sigma, sg, x_star, g_star, organ,
                                                           parts)
            # with live graphs the gradients are the graphs' own persistent buffers: zeroed,
            # never set to None (the graphs zero them themselves at each replay)
            keep_grads = graphs is not None and not graphs.failed
            if res is not None:
                loss, l_t, l_g, gn = res
            else:
                x_hat, g_hat = _run(net, y, E, T, sigma, sg, E_g, guide_only)
                l_g = loss_fn(*apply_loss_mask(g_star, g_hat, organ, use_organ_mask), sigma)
                if guide_only:
                    l_t, loss = torch.zeros_like(l_g), l_g
                else:
                    l_t = loss_fn(*apply_loss_mask(x_star, x_hat, organ, use_organ_mask), sigma)
                    loss = l_t + float(guide_loss_weight) * l_g
                opt.zero_grad(set_to_none=not keep_grads)
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(
                    net.parameters(), clip_grad if clip_grad is not None else float("inf"))
            if not (torch.isfinite(loss) and torch.isfinite(gn)):
                n_skip += 1                     # a non-finite step never reaches the weights
                opt.zero_grad(set_to_none=not keep_grads)
                continue
            opt.step()
            if hasattr(net, "project"):
                net.project()
            if sched is not None:
                sched.step()
            run["loss"] += float(loss.detach())
            run["target"] += float(l_t.detach())
            run["guide"] += float(l_g.detach())
            n_ok += 1
        global_step = (epoch + 1) * steps_per_epoch
        if n_ok == 0:
            raise RuntimeError(f"[epoch {epoch}] every step was non-finite")
        avg = {k: v / n_ok for k, v in run.items()}
        best_loss = min(best_loss, avg["loss"])
        if wandb:
            wandb.log({"train/loss": avg["loss"], "train/loss_target": avg["target"],
                       "train/loss_guide": avg["guide"], "train/skipped": n_skip,
                       "train/lr": get_lr(opt)[0], "train/epoch": epoch}, step=global_step)

        at_val = bool(val_every_epochs) and (epoch + 1) % val_every_epochs == 0
        val = None
        if val_loader is not None and at_val:
            t_val = time.time()
            val = _validate(net, val_loader, device,
                            dict(meas, kspace_type=val_kspace_type or kspace_type),
                            val_noise_std, val_seed, guide_val_offset, metric_range, wandb,
                            global_step, epoch, use_organ_mask)
            head = ("val" if guide_only else
                    f"val target PSNR {val['psnr']:.2f} dB (zf {val['zf_psnr']:.2f}),")
            print(f"[epoch {epoch}] {head} guide PSNR {val['guide_psnr']:.2f} dB "
                  f"(zf {val['guide_zf_psnr']:.2f}) -- {time.time() - t_val:.0f}s")
            if save_ckpt_fn and math.isfinite(val[best_key]) and val[best_key] > best_val_psnr:
                best_val_psnr = val[best_key]
                save_ckpt_fn(bestval_path, model=net, step=global_step,
                             backtrack_count=backtrack_count, best_loss=best_loss,
                             best_val_loss=-best_val_psnr)
        if save_ckpt_fn and (at_val or epoch + 1 == num_epochs):
            save_ckpt_fn(ckpt_path, model=net, optimizer=opt, scheduler=sched, step=global_step,
                         backtrack_count=backtrack_count, best_loss=best_loss,
                         best_val_loss=None if val is None else -float(val[best_key]))
    return net


def _panels(x_star, x_hat, x_zf, g_star, g_hat, g_zf, mask, metric_range, epoch, meas):
    """{"val/recon_example": (panel, caption), "val/guide_example": ...} of the first slice,
    each [zero-filled | recon | reference | |residual| x4] as the recon loop draws it
    (visualization/image.py::recon_panel), masked like the metrics. The target's panel ends with
    the guide's reconstruction (own scale); the guide's panel is scored against the fully sampled
    guide, its zero-filled tile the side scan as acquired (equispaced, no ACS)."""
    def m(t):
        return None if t is None else (t[:1] if mask is None else t[:1] * mask[:1])

    out = {}
    for key, ref, est, zf, extra, what in (
            ("val/recon_example", x_star, x_hat, x_zf, [m(g_hat)], "target"),
            ("val/guide_example", g_star, g_hat, g_zf, [], "guide")):
        if est is None:                  # guide_only: no target reconstruction
            continue
        img, st = recon_panel(m(ref), m(est), zero_filled=m(zf), guides=extra)
        s1 = compute_metrics(ref[:1].abs(), est[:1].abs(), data_range=metric_range,
                             mask=None if mask is None else mask[:1])
        if what == "guide":
            R, nacs = meas["guide_R"], int(meas["guide_acs_lines"] or 0)
        else:
            R = meas["R"]
            nacs = resolve_acs_lines(ref.shape[-1], meas["acs_lines"], meas["center_frac"])
        acs = f"acs {nacs}" if nacs else "no ACS"
        cap = (f"epoch {epoch} | {what}: zero-filled | recon | "
               f"{'fully sampled' if what == 'guide' else 'ground truth'} | "
               f"|residual| x{st['gain']:g}"
               + (" | guide recon (own scale)" if extra else "") + "\n"
               f"R={R:g} {acs} | this slice{' [organ mask]' if mask is not None else ''}: "
               f"PSNR {float(s1['psnr']):.2f} dB, SSIM {float(s1['ssim']):.4f}")
        out[key] = (img, cap)
    return out


@torch.no_grad()
def _validate(net, loader, device, meas, noise_std, seed, guide_offset, metric_range, wandb,
              global_step, epoch, use_organ_mask=False):
    net.eval()
    gen = torch.Generator(device=device).manual_seed(int(seed or 0))
    keys = ("psnr", "ssim", "zf_psnr", "zf_ssim", "guide_psnr", "guide_ssim", "guide_zf_psnr",
            "guide_zf_ssim")
    acc = {k: 0.0 for k in keys}
    n, panel = 0, None
    for batch in loader:
        y, E, T, sigma, sg, x_star, g_star, x_zf, g_zf, organ, E_g = _measure(
            batch, net, device, noise_std=noise_std, generator=gen, guide_offset=guide_offset,
            **meas)
        x_hat, g_hat = _run(net, y, E, T, sigma, sg, E_g, meas.get("guide_only", False))
        b = x_star.shape[0]
        for pre, est, ref in (("", x_hat, x_star), ("zf_", x_zf, x_star),
                              ("guide_", g_hat, g_star), ("guide_zf_", g_zf, g_star)):
            if est is None:
                continue
            m = compute_metrics(ref.abs(), est.abs(), data_range=metric_range,
                                mask=organ if use_organ_mask else None)
            acc[pre + "psnr"] += float(m["psnr"]) * b
            acc[pre + "ssim"] += float(m["ssim"]) * b
        n += b
        if panel is None:
            panel = _panels(x_star, x_hat, x_zf, g_star, g_hat, g_zf,
                            organ if use_organ_mask else None, metric_range, epoch, meas)
    net.train()
    res = {k: v / max(n, 1) for k, v in acc.items()}
    if meas.get("guide_only", False):
        # no target reconstruction: its metrics are not 0, they do not exist -- logging zeros put
        # a flat val/psnr = 0 line beside the target runs in every val/psnr chart (2026-12-07)
        res = {k: v for k, v in res.items() if k.startswith("guide_")}
    if wandb:
        log = {f"val/{k}": v for k, v in res.items()}
        if panel is not None and hasattr(wandb, "Image"):
            # wandb_image: wandb >= 0.29 no longer scales a [0, 1] float panel to 0..255 -- a
            # bare wandb.Image logged these panels black (2026-12-05)
            for key, (img, cap) in panel.items():
                log[key] = wandb_image(img, caption=cap)
        wandb.log(log, step=global_step)
    else:
        print("[VAL joint] " + " ".join(f"{k}={v:.4f}" for k, v in res.items()))
    return res
