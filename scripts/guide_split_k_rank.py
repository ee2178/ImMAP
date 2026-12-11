#!/usr/bin/env python3
"""
What rank do GuideSplit's K maps actually learn? Singular values of every layer's latent maps,
to read off how many latent dimensions (Ms) the trained nets use.

    python scripts/guide_split_k_rank.py <run_dir> [<run_dir> ...] --out results/k_rank

Per layer, GuideSplit asks A_t x ~ K_t s and A_g g ~ K_g s for ONE latent s in C^Ms, with
K = gate x W and W: C^Ms -> C^M a complex 1x1 map (weight M x Ms). The gate is a per-pixel scalar
per head, so it rescales rows but adds no latent directions. Per layer this reads:

    W_t, W_g        each contrast's expansion of the latent (M x Ms)
    J = [W_t; W_g]  the joint map (2M x Ms): its rank is the number of latent directions that reach
                    EITHER contrast, the honest count of the Ms the layer uses
    Wh_t, Wh_g      the learned adjoints (Ms x M), untied runs only (tie_adjoint: Wh = W^H)
    angles          the principal angles between W_t's and W_g's column spaces at J's 95%-energy
                    rank -- do the two contrasts use the same latent directions?

and, per spectrum (sigma_1 >= sigma_2 >= ...): the energy ranks (how many sigma_i^2 hold 90 / 95 /
99% of the total), the count above 1% / 10% of sigma_1, and the entropy effective rank
exp(H(sigma / sum sigma)) (Roy & Vetterli 2007). The EMA weights are read when the checkpoint has
them (what evaluation uses). A run barely past init is the flat-spectrum reference: a learned low
rank shows as the trained spectra falling well below it.

Caveat: W's singular values are not the whole story -- R(s)'s per-channel thresholds act on s, so a
weak direction of W can still carry signal if s is large along it. The latent's own activations
(PCA of s on data) would settle that; this is the weight-only first look.
"""

import argparse
import json
import os
import re

import numpy as np
import torch


def complex_weight(sd, prefix):
    r, i = sd.get(prefix + ".conv_real.weight"), sd.get(prefix + ".conv_imag.weight")
    if r is None:
        return None
    return (r[:, :, 0, 0].double() + 1j * i[:, :, 0, 0].double()).numpy()


def spectrum_stats(s):
    s = np.asarray(s, dtype=np.float64)
    e = np.cumsum(s ** 2) / np.sum(s ** 2)
    p = s / s.sum()
    return dict(n=int(len(s)),
                energy90=int(np.searchsorted(e, 0.90) + 1),
                energy95=int(np.searchsorted(e, 0.95) + 1),
                energy99=int(np.searchsorted(e, 0.99) + 1),
                above10pct=int((s >= 0.1 * s[0]).sum()),
                above1pct=int((s >= 0.01 * s[0]).sum()),
                erank=float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum())))


def principal_angles(A, B, r):
    """Degrees between the top-r left singular subspaces of A and B."""
    Ua = np.linalg.svd(A, full_matrices=False)[0][:, :r]
    Ub = np.linalg.svd(B, full_matrices=False)[0][:, :r]
    c = np.clip(np.linalg.svd(Ua.conj().T @ Ub, compute_uv=False), 0, 1)
    return np.degrees(np.arccos(c))


def load_state(run_dir, which):
    ck = torch.load(os.path.join(run_dir, "net.ckpt"), map_location="cpu", weights_only=False)
    step = ck.get("step")
    sd = ck.get("model_state_dict") or ck
    used = "model"
    if which == "ema" and isinstance(ck.get("ema_state_dict"), dict) and ck["ema_state_dict"]:
        ema = ck["ema_state_dict"]
        ema = ema.get("shadow", ema.get("state_dict", ema)) if isinstance(ema, dict) else ema
        if any(k.endswith("W_t.conv_real.weight") for k in ema):
            sd = {re.sub(r"^(module\.|_orig_mod\.)+", "", k): v for k, v in ema.items()}
            used = "ema"
    return sd, step, used


def analyse(run_dir, which):
    sd, step, used = load_state(run_dir, which)
    layers = sorted({int(m.group(1)) for k in sd for m in [re.match(r"layers\.(\d+)\.W_t\.", k)] if m})
    out = dict(run=os.path.basename(run_dir.rstrip("/")), step=step, weights=used, layers=[])
    for li in layers:
        p = f"layers.{li}."
        W_t, W_g = complex_weight(sd, p + "W_t"), complex_weight(sd, p + "W_g")
        Wh_t, Wh_g = complex_weight(sd, p + "Wh_t"), complex_weight(sd, p + "Wh_g")
        mats = dict(W_t=W_t, W_g=W_g, J=np.concatenate([W_t, W_g], axis=0))
        if Wh_t is not None:
            mats.update(Wh_t=Wh_t, Wh_g=Wh_g)
        row = dict(layer=li, M=int(W_t.shape[0]), Ms=int(W_t.shape[1]))
        for n, A in mats.items():
            s = np.linalg.svd(A, compute_uv=False)
            row[n] = dict(spectrum_stats(s), sigma=(s / s[0]).tolist(), sigma1=float(s[0]))
        r = max(1, row["J"]["energy95"])
        ang = principal_angles(W_t, W_g, min(r, W_t.shape[1]))
        row["angles_deg"] = dict(r=int(len(ang)), median=float(np.median(ang)),
                                 max=float(ang.max()), frac_below_30=float((ang < 30).mean()))
        if Wh_t is not None:      # how far the learned adjoint is from W^H (relative Frobenius)
            row["adj_gap_t"] = float(np.linalg.norm(Wh_t - W_t.conj().T) / np.linalg.norm(W_t))
            row["adj_gap_g"] = float(np.linalg.norm(Wh_g - W_g.conj().T) / np.linalg.norm(W_g))
        out["layers"].append(row)
    return out


def plot(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(results)
    fig, axes = plt.subplots(2, n, figsize=(4.2 * n, 7.6), squeeze=False)
    for j, res in enumerate(results):
        L = len(res["layers"])
        cmap = plt.cm.viridis(np.linspace(0.0, 0.9, L))
        ax = axes[0, j]
        for c, row in zip(cmap, res["layers"]):
            s = np.asarray(row["J"]["sigma"])
            ax.semilogy(np.arange(1, len(s) + 1), s, color=c, lw=1.4)
        ax.axhline(0.1, color="0.6", lw=0.8, ls="--")
        ax.axhline(0.01, color="0.6", lw=0.8, ls=":")
        ax.set_ylim(1e-3, 1.2)
        ax.set_xlabel("index i")
        ax.set_title(f"{res['run']}\nstep {res['step']} ({res['weights']}): "
                     f"σ_i/σ_1 of J=[W_t;W_g]", fontsize=8)
        if j == 0:
            ax.set_ylabel("normalized singular value (layer: dark → light = first → last)")
        ax = axes[1, j]
        lay = [r["layer"] for r in res["layers"]]
        for key, ls, lab in (("energy95", "-", "J 95% energy"), ("energy99", "--", "J 99% energy"),
                             ("erank", ":", "J entropy rank")):
            ax.plot(lay, [r["J"][key] for r in res["layers"]], ls, color="C0", lw=1.8, marker="o",
                    ms=3, label=lab)
        ax.plot(lay, [r["W_t"]["energy95"] for r in res["layers"]], "-", color="C1", lw=1.2,
                marker="o", ms=3, label="W_t 95%")
        ax.plot(lay, [r["W_g"]["energy95"] for r in res["layers"]], "-", color="C2", lw=1.2,
                marker="o", ms=3, label="W_g 95%")
        ax.axhline(res["layers"][0]["Ms"], color="k", lw=0.8, label="Ms")
        ax.set_ylim(0, res["layers"][0]["Ms"] * 1.08)
        ax.set_xlabel("layer")
        if j == 0:
            ax.set_ylabel("rank")
        ax.legend(frameon=False, fontsize=7)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--weights", default="ema", choices=("ema", "model"))
    ap.add_argument("--out", default="results/k_rank")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    results = [analyse(r, args.weights) for r in args.runs]
    for res in results:
        print(f"\n{res['run']}  step {res['step']}  ({res['weights']} weights)")
        print(f"{'layer':>5} {'Ms':>4} | {'J e90':>5} {'e95':>4} {'e99':>4} {'>10%':>4} {'erank':>6} | "
              f"{'Wt e95':>6} {'Wg e95':>6} | {'angle med':>9} | {'adj gap t/g':>11}")
        for r in res["layers"]:
            J = r["J"]
            gap = (f"{r['adj_gap_t']:.2f}/{r['adj_gap_g']:.2f}" if "adj_gap_t" in r else "tied")
            print(f"{r['layer']:>5} {r['Ms']:>4} | {J['energy90']:>5} {J['energy95']:>4} "
                  f"{J['energy99']:>4} {J['above10pct']:>4} {J['erank']:>6.1f} | "
                  f"{r['W_t']['energy95']:>6} {r['W_g']['energy95']:>6} | "
                  f"{r['angles_deg']['median']:>9.1f} | {gap:>11}")
    with open(os.path.join(args.out, "k_rank.json"), "w") as f:
        json.dump(results, f)
    plot(results, os.path.join(args.out, "k_rank.png"))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
