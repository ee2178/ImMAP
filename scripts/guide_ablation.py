"""How much does a guided recon net USE its guide? Guide ablations, plus NCSR-LPDS's attention.

For each run, on the same val slices and the same noise-free measurement (the dump's code path,
evaluation/tasks.py::recon), the net is run with:

    real   the guide as trained
    zero   the guide replaced by zeros (no guide information at all)
    flip   the guide rotated 180 degrees (right contrast and statistics, wrong anatomy)

and scored as the dump scores (PSNR peak 1 / SSIM / NRMSE inside the organ mask). A net that
exploits the guide loses a lot under zero / flip; one that has learned to ignore it does not.
(`flip` acts on the guide in the domain the net takes it: an image for LGGS / NCSR, k-space for
a k-space guide.)

For an NCSR-LPDS run (models/ncsr_lpds.py) the real pass also records, per layer:

  attention mass on the guide windows: sum over the guide offsets of P = |Gamma| (one softmax
      over the self and guide windows), averaged over pixels, and weighted by the query energy
      |q|^2 (where the codes have structure). "uniform" is what a flat softmax gives: the guide
      window's share of all offsets (11x11 guide vs 7x7 - 1 self: 0.716).
  how much of the target code each prediction explains, with a = A x the layer's code:
      self   ||beta Gamma_zz a|| / ||a||            (W_o, W_v included)
      guide  ||beta p_g|| / ||a||,  p_g = W_o Gamma_zw W_v A_g w
      res_s  ||a - beta Gamma_zz a|| / ||a||        what the l1 sees with the self term only
      res    ||a - beta (Gamma_zz a + p_g)|| / ||a||  ... and with the guide's prediction too
      cos    |<a, p_g>| / (||a|| ||p_g||)           does the guide predict the code's direction
  res_s - res is what the guide removes from the sparse residual: the contrast transfer the
  prior achieves at that layer.

    python scripts/guide_ablation.py trained_nets/guided_recon/knee/s4_noise-vlow_supp/{ncsr_lpds_R8_g1,lggs_guide_w_qkrandn_R8_g1,tgvn_c6_ownmaps_R8_g1}
"""
import argparse
import os
import random
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "scripts")]

MODES = ("real", "zero", "flip")


def _map_guide(guide, fn):
    if guide is None:
        return None
    if isinstance(guide, (list, tuple)):
        return type(guide)(_map_guide(g, fn) for g in guide)
    return fn(guide)


GUIDE_FN = {"real": lambda g: g,
            "zero": torch.zeros_like,
            "flip": lambda g: torch.flip(g, dims=(-2, -1))}


# ---- NCSR-LPDS probe --------------------------------------------------------------------------
class NCSRProbe:
    """Wraps models.ncsr_lpds.joint_adjacency and NCSRLPDSLayer.run to record the guide's share
    of the attention and of the code's prediction (module docstring). Off unless `on`."""

    def __init__(self):
        import models.ncsr_lpds as nl
        self.nl, self.on = nl, False
        self.mass, self.terms = [], []
        self._ja, self._run = nl.joint_adjacency, nl.NCSRLPDSLayer.run
        probe = self

        def ja(q, k_self, k_guides, so, go, eps=1e-8, mask_center=False):
            G = probe._ja(q, k_self, k_guides, so, go, eps, mask_center=mask_center)
            if probe.on and k_guides:
                ns = 1 if len(so) else 0
                mg = sum(g.abs().sum(dim=2) for g in G[ns:]).float()     # (B, h, H, W)
                wq = q.abs().pow(2).sum(dim=2).float()
                n_self = len(so) - int(bool(mask_center and len(so)))
                n_g = len(go) * len(k_guides)
                probe.mass.append(dict(mean=float(mg.mean()),
                                       qweighted=float((mg * wq).sum() / wq.sum()),
                                       over_half=float((mg > 0.5).float().mean()),
                                       uniform=n_g / (n_g + n_self)))
            return G

        def run(layer, state, y_tilde, guides, attn, E=None, sigma=None, G=None,
                use_checkpoint=None, v=None):
            out, Gn = probe._run(layer, state, y_tilde, guides, attn, E=E, sigma=sigma, G=G,
                                 use_checkpoint=use_checkpoint, v=v)
            if probe.on and v is not None and Gn[0] is not None:
                x = y_tilde if state is None else state[0]
                a = layer.analysis(x)
                beta = layer.beta()
                selft = a - layer._K(a, Gn[0], attn, beta)               # beta W_o Gzz W_v a
                gt = beta * Gn[-1]                                       # beta p_g
                na = a.norm()
                res_s, res = a - selft, a - selft - gt
                cos = (torch.vdot(a.flatten(), Gn[-1].flatten()).abs()
                       / (na * Gn[-1].norm()).clamp_min(1e-30))
                probe.terms.append(dict(self=float(selft.norm() / na), guide=float(gt.norm() / na),
                                        res_s=float(res_s.norm() / na), res=float(res.norm() / na),
                                        cos=float(cos), beta=float(beta.mean())))
            return out, Gn

        nl.joint_adjacency = ja
        nl.NCSRLPDSLayer.run = run


# ---- driver ----------------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+")
    p.add_argument("--ckpt", default="net_bestval.ckpt")
    p.add_argument("--n", type=int, default=8, help="slices, one per val volume")
    p.add_argument("--slices", default="12:25", help="source slice range to draw from")
    p.add_argument("--sample-seed", type=int, default=0)
    p.add_argument("--seed", type=int, default=1234, help="measurement seed (per slice: + k)")
    p.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    a = p.parse_args()

    import dump_eval as de
    import training.recon as tr
    from datasets.registry import build_loader
    from evaluation.metrics import build_metrics
    from evaluation.tasks import EVAL_KSPACE_TYPE, build_adapter, default_sigma, force_organ_mask
    from torch.utils.data import DataLoader, Subset

    os.chdir(REPO)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    metric_fns = build_metrics(["psnr", "ssim", "nrmse"])
    adapter = build_adapter("recon")
    lo, hi = (int(s) for s in a.slices.split(":"))
    real_forward = tr._forward
    probe, keys, summary = None, None, {}

    for run_dir in a.runs:
        name = os.path.basename(run_dir.rstrip("/"))
        if not os.path.exists(os.path.join(run_dir, a.ckpt)):
            print(f"[skip] {name}: no {a.ckpt}")
            continue
        cfg, net, _, step = de.load_run(run_dir, dev, a.ckpt)
        force_organ_mask(cfg)
        cfg.setdefault("training", {})["val_kspace_type"] = EVAL_KSPACE_TYPE
        is_ncsr = type(net).__name__ == "NCSRLPDSNet"
        if is_ncsr and probe is None:
            probe = NCSRProbe()
        val = dict(cfg["data"]["val"])
        val.update(enumerate_slices=True, start_slice=lo, end_slice=hi, batch_size=1,
                   num_workers=0)
        ds = build_loader(val, shuffle=False, drop_last=False).dataset
        where = {ds.item_id(i): i for i in range(len(ds))}
        if keys is None:                   # the slices: drawn once, from the first run's val set
            by_vol = {}
            for v_, s_ in where:
                by_vol.setdefault(v_, []).append(s_)
            rng = random.Random(a.sample_seed)
            vols = sorted(by_vol)
            rng.shuffle(vols)
            keys = [(v_, rng.choice(sorted(by_vol[v_]))) for v_ in vols[:a.n]]
            print("slices:", keys)
        print(f"\n#### {name} @ step {step}: {type(net).__name__}", flush=True)
        res = {m: [] for m in a.modes}
        for k, key in enumerate(keys):
            if key not in where:
                print(f"  [skip] {key}: not in this run's val set")
                continue
            batch = next(iter(DataLoader(Subset(ds, [where[key]]), batch_size=1)))
            for mode in a.modes:
                fn = GUIDE_FN[mode]
                tr._forward = lambda net_, y, E, sigma, guide: real_forward(   # noqa: E731
                    net_, y, E, sigma, _map_guide(guide, fn))
                if probe is not None:
                    probe.on = is_ncsr and mode == "real"
                try:
                    with torch.no_grad():
                        gt, rec, om = adapter(net, batch, cfg, dev, default_sigma(cfg),
                                              torch.Generator(device=dev).manual_seed(a.seed + k),
                                              None)
                finally:
                    tr._forward = real_forward
                    if probe is not None:
                        probe.on = False
                res[mode].append({n: float(f(gt, rec, mask=om).reshape(-1)[0])
                                  for n, f in metric_fns.items()})
        print(f"  {'guide':<6}{'psnr':>8}{'ssim':>8}{'nrmse':>8}{'d psnr':>9}{'d ssim':>9}")
        base = {n: np.mean([r[n] for r in res["real"]]) for n in ("psnr", "ssim", "nrmse")} \
            if "real" in res and res["real"] else None
        for mode in a.modes:
            if not res[mode]:
                continue
            m = {n: np.mean([r[n] for r in res[mode]]) for n in ("psnr", "ssim", "nrmse")}
            d = (f"{m['psnr'] - base['psnr']:9.2f}{m['ssim'] - base['ssim']:9.4f}"
                 if base and mode != "real" else "")
            print(f"  {mode:<6}{m['psnr']:8.2f}{m['ssim']:8.4f}{m['nrmse']:8.4f}{d}")
            summary.setdefault(name, {})[mode] = m

        if is_ncsr and probe is not None and probe.terms:
            K = len(net.layers)
            n_fwd = len(probe.terms) // K
            print(f"\n  NCSR attention, real guide, mean over {n_fwd} slices "
                  f"(refresh layers: every {net.dK})")
            refresh = list(range(0, K, net.dK))
            print(f"  {'layer':>5}{'guide mass':>12}{'q-weighted':>12}{'>0.5':>8}{'uniform':>9}")
            for j, li in enumerate(refresh):
                ms = probe.mass[j::len(refresh)]
                print(f"  {li:5d}{np.mean([m['mean'] for m in ms]):12.3f}"
                      f"{np.mean([m['qweighted'] for m in ms]):12.3f}"
                      f"{np.mean([m['over_half'] for m in ms]):8.2f}{ms[0]['uniform']:9.3f}")
            print(f"\n  {'layer':>5}{'beta':>7}{'self':>8}{'guide':>8}{'res_s':>8}{'res':>8}"
                  f"{'gain':>8}{'cos(a,p_g)':>12}")
            for li in range(K):
                ts = probe.terms[li::K]
                t = {n: np.mean([x[n] for x in ts]) for n in ts[0]}
                print(f"  {li:5d}{t['beta']:7.2f}{t['self']:8.3f}{t['guide']:8.3f}"
                      f"{t['res_s']:8.3f}{t['res']:8.3f}{t['res_s'] - t['res']:8.3f}"
                      f"{t['cos']:12.3f}")
            probe.mass.clear()
            probe.terms.clear()
        del net
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    print("\n#### summary: mean over the slices (d = change from the real guide)")
    print(f"{'run':<32}{'real psnr':>10}{'zero d':>9}{'flip d':>9}{'real ssim':>11}"
          f"{'zero d':>9}{'flip d':>9}")
    for name, s in summary.items():
        r = s.get("real")
        if not r:
            continue
        dz = {n: s["zero"][n] - r[n] for n in r} if "zero" in s else None
        df = {n: s["flip"][n] - r[n] for n in r} if "flip" in s else None
        print(f"{name:<32}{r['psnr']:10.2f}"
              + (f"{dz['psnr']:9.2f}" if dz else f"{'-':>9}")
              + (f"{df['psnr']:9.2f}" if df else f"{'-':>9}")
              + f"{r['ssim']:11.4f}"
              + (f"{dz['ssim']:9.4f}" if dz else f"{'-':>9}")
              + (f"{df['ssim']:9.4f}" if df else f"{'-':>9}"))


if __name__ == "__main__":
    main()
