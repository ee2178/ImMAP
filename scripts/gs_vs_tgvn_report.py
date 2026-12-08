#!/usr/bin/env python3
"""Two dumped guided-recon runs head to head, and whether their failures follow the coil maps.

    python scripts/gs_vs_tgvn_report.py \
        --dump-root trained_nets/guided_recon/knee/s4_noise-vlow_supp \
        --a guide_split_ms32_dualcdl_R8_g1 --a-label GuideSplit --a-maps espirit \
        --b tgvn_c6_ownmaps_R8_g1 --b-label "TGVN own maps" --b-maps learned \
        --maps results/smap_check_R8_g1.csv --out figures/out/gs_vs_tgvn_ownmaps_R8_quant \
        --rows figures/rows/gs_vs_tgvn_ownmaps_R8.json         --also "tgvn_c6_R8_g1=TGVN ESPIRiT maps=espirit"         --exclude file1001173:22 file1001173:23 file1001173:24

--also RUN=LABEL=MAPS adds a run to the table (its means, and its paired difference against A
and B with the same CIs); with --maps, also Spearman(its PSNR gap to B, its map-ceiling gap to
B's). --exclude drops slices everywhere (table, panels, rows) -- e.g. slices whose scoring mask
is visibly wrong.

Reads the per-slice metrics scripts/dump_eval.py stored (`<run>/eval_dump/<volume>.h5`) and the
per-slice map metrics of scripts/smap_failure_check.py, and writes into --out:

  table.md      mean metrics per net, the paired difference with a 95% bootstrap CI over VOLUMES
                (slices of one knee are not independent), the share of slices each net wins
  slices.csv    the joined per-slice table
  quant.png/pdf three panels: per-slice PSNR of one net against the other; the PSNR gap against
                the gap in map ceilings; each net's PSNR against its own maps' ceiling
and, with --rows, the figure rows: a typical slice, each net's biggest win, the slice both do
worst on (distinct volumes).
"""
import argparse
import csv
import glob
import json
import os

import h5py
import numpy as np

METRICS = (("psnr", +1), ("ssim", +1), ("nrmse", -1), ("lpips", -1))
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b", "#e6e6e6"


def read_dump(root, run):
    out = {}
    for f in sorted(glob.glob(os.path.join(root, run, "eval_dump", "*.h5"))):
        vol = os.path.splitext(os.path.basename(f))[0]
        with h5py.File(f, "r") as h:
            sl = h["slice_index"][()]
            for i, s in enumerate(sl):
                out[(vol, int(s))] = {m: float(h[f"{m}_slice"][i]) for m, _ in METRICS
                                      if f"{m}_slice" in h}
    if not out:
        raise SystemExit(f"no dump for {run} under {root}")
    return out


def read_maps(path):
    if not path:
        return {}
    with open(path, newline="") as f:
        return {(r["volume"], int(r["slice"])): {k: float(v) for k, v in r.items()
                                                  if k not in ("volume", "slice")}
                for r in csv.DictReader(f)}


def boot_ci(per_vol, n=10000, seed=0):
    """95% CI of the mean of per-volume values, resampling volumes."""
    rng = np.random.default_rng(seed)
    v = np.asarray(per_vol)
    means = v[rng.integers(0, len(v), size=(n, len(v)))].mean(1)
    return np.percentile(means, [2.5, 97.5])


def spearman(x, y):
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dump-root", required=True)
    p.add_argument("--a", required=True); p.add_argument("--a-label", default="A")
    p.add_argument("--a-maps", default="espirit")
    p.add_argument("--b", required=True); p.add_argument("--b-label", default="B")
    p.add_argument("--b-maps", default="learned")
    p.add_argument("--maps", help="scripts/smap_failure_check.py CSV")
    p.add_argument("--out", required=True)
    p.add_argument("--rows", help="write the figure rows here (figures/rows/<VARIANT>.json)")
    p.add_argument("--also", nargs="*", default=[], metavar="RUN=LABEL=MAPS")
    p.add_argument("--exclude", nargs="*", default=[], metavar="VOLUME:SLICE")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    A, B, M = read_dump(a.dump_root, a.a), read_dump(a.dump_root, a.b), read_maps(a.maps)
    also = []
    for spec in a.also:
        run, lab, maps = (spec.split("=") + ["", ""])[:3]
        also.append((run, lab or run, maps, read_dump(a.dump_root, run)))
    excl = {(v, int(sl)) for v, sl in (e.rsplit(":", 1) for e in a.exclude)}
    keys = set(A) & set(B)
    for _, _, _, C in also:
        keys &= set(C)
    if len(keys) < len(set(A) | set(B)):
        print(f"[warn] {len(set(A) | set(B)) - len(keys)} slices not dumped for every run")
    if excl - keys:
        print(f"[warn] --exclude names slices not in the dumps: {sorted(excl - keys)}")
    keys = sorted(keys - excl)
    rows = []
    for k in keys:
        r = dict(volume=k[0], slice=k[1])
        for m, _ in METRICS:
            if m in A[k] and m in B[k]:
                r[f"{m}_a"], r[f"{m}_b"] = A[k][m], B[k][m]
        for j, (_, _, _, C) in enumerate(also):
            for m, _ in METRICS:
                if m in C[k]:
                    r[f"{m}_c{j}"] = C[k][m]
        r.update(M.get(k, {}))
        rows.append(r)
    with open(os.path.join(a.out, "slices.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    vols = sorted({r["volume"] for r in rows})
    lines = [f"# {a.a_label} vs {a.b_label}", "",
             f"{len(rows)} slices from {len(vols)} volumes (`{a.a}` vs `{a.b}`). "
             f"Difference = {a.a_label} - {a.b_label}; 95% CI by resampling volumes."
             + (f" Excluded: {', '.join(f'{v}:{sl}' for v, sl in sorted(excl))}." if excl else ""),
             "",
             f"| metric | {a.a_label} | {a.b_label} | difference [95% CI] | "
             f"{a.a_label} better on |", "|---|---|---|---|---|"]
    for m, sign in METRICS:
        if f"{m}_a" not in rows[0]:
            continue
        xa = np.array([r[f"{m}_a"] for r in rows]); xb = np.array([r[f"{m}_b"] for r in rows])
        d = xa - xb
        pv = [np.mean([r[f"{m}_a"] - r[f"{m}_b"] for r in rows if r["volume"] == v]) for v in vols]
        lo, hi = boot_ci(pv)
        win = np.mean(sign * d > 0)
        lines.append(f"| {m.upper()} | {xa.mean():.4f} ± {xa.std():.4f} | {xb.mean():.4f} ± "
                     f"{xb.std():.4f} | {np.mean(pv):+.4f} [{lo:+.4f}, {hi:+.4f}] | "
                     f"{win:.0%} of slices |")
    for j, (run, lab, maps, _) in enumerate(also):
        lines += ["", f"## {lab} (`{run}`)", "",
                  f"| metric | {lab} | - {a.a_label} [95% CI] | - {a.b_label} [95% CI] |",
                  "|---|---|---|---|"]
        for m, sign in METRICS:
            if f"{m}_c{j}" not in rows[0]:
                continue
            xc = np.array([r[f"{m}_c{j}"] for r in rows])
            cells = []
            for o in ("a", "b"):
                pv = [np.mean([r[f"{m}_c{j}"] - r[f"{m}_{o}"] for r in rows if r["volume"] == v])
                      for v in vols]
                lo, hi = boot_ci(pv)
                cells.append(f"{np.mean(pv):+.4f} [{lo:+.4f}, {hi:+.4f}]")
            lines.append(f"| {m.upper()} | {xc.mean():.4f} ± {xc.std():.4f} | {cells[0]} | {cells[1]} |")
        if maps and all(f"ceil_{maps}" in r and f"ceil_{a.b_maps}" in r for r in rows):
            pc = np.array([r[f"psnr_c{j}"] for r in rows]); pb_ = np.array([r["psnr_b"] for r in rows])
            cc = np.array([r[f"ceil_{maps}"] for r in rows]); cb_ = np.array([r[f"ceil_{a.b_maps}"] for r in rows])
            lines += ["", f"Spearman({lab} - {a.b_label} PSNR, {maps} - {a.b_maps} map ceiling) = "
                      f"{spearman(pc - pb_, cc - cb_):+.2f}; Spearman({lab} PSNR, {maps} ceiling) = "
                      f"{spearman(pc, cc):+.2f}."]
    have_maps = all(f"ceil_{a.a_maps}" in r and f"ceil_{a.b_maps}" in r for r in rows)
    if have_maps:
        ca = np.array([r[f"ceil_{a.a_maps}"] for r in rows])
        cb = np.array([r[f"ceil_{a.b_maps}"] for r in rows])
        pa = np.array([r["psnr_a"] for r in rows]); pb = np.array([r["psnr_b"] for r in rows])
        lines += ["", "## Coil maps", "",
                  "Map ceiling = PSNR of the fully sampled coil images combined with that net's "
                  "maps (what the maps alone allow a magnitude image). Alignment = mean "
                  "|s^H s_ref| / (|s| |s_ref|) against the stored maps the reference was built with.",
                  "", "| | " + f"{a.a_label} ({a.a_maps})" + " | " + f"{a.b_label} ({a.b_maps})" + " |",
                  "|---|---|---|",
                  f"| map ceiling, median [min] | {np.median(ca):.2f} [{ca.min():.2f}] dB | "
                  f"{np.median(cb):.2f} [{cb.min():.2f}] dB |"]
        if f"align_{a.a_maps}" in rows[0]:
            la = np.array([r[f"align_{a.a_maps}"] for r in rows])
            lb = np.array([r[f"align_{a.b_maps}"] for r in rows])
            lines.append(f"| alignment, median [min] | {np.median(la):.4f} [{la.min():.4f}] | "
                         f"{np.median(lb):.4f} [{lb.min():.4f}] |")
        lines += [f"| Spearman(net PSNR, own map ceiling) | {spearman(pa, ca):+.2f} | "
                  f"{spearman(pb, cb):+.2f} |", "",
                  f"Spearman(PSNR gap, map-ceiling gap) = {spearman(pa - pb, ca - cb):+.2f} "
                  f"(positive: the net with the better maps on a slice tends to win it).", "",
                  "Worst slices (lowest PSNR), with their map ceilings:", "",
                  f"| net | volume:slice | PSNR | {a.a_maps} ceiling | {a.b_maps} ceiling |",
                  "|---|---|---|---|---|"]
        for lab, x in ((a.a_label, pa), (a.b_label, pb)):
            for i in np.argsort(x)[:5]:
                lines.append(f"| {lab} | {rows[i]['volume']}:{rows[i]['slice']} | {x[i]:.2f} | "
                             f"{ca[i]:.2f} | {cb[i]:.2f} |")
    with open(os.path.join(a.out, "table.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # ---- the quantitative figure --------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelcolor": INK,
                         "text.color": INK, "font.family": "DejaVu Sans"})
    pa = np.array([r["psnr_a"] for r in rows]); pb = np.array([r["psnr_b"] for r in rows])
    n = 3 if have_maps else 1
    fig, axs = plt.subplots(1, n, figsize=(3.3 * n, 3.1), squeeze=False)
    ax = axs[0, 0]
    lo_, hi_ = min(pa.min(), pb.min()) - 0.5, max(pa.max(), pb.max()) + 0.5
    ax.plot([lo_, hi_], [lo_, hi_], color=MUTED, lw=1, ls="--", zorder=1)
    ax.scatter(pb, pa, s=14, color=BLUE, edgecolor="white", linewidth=0.6, zorder=2)
    ax.set_xlim(lo_, hi_); ax.set_ylim(lo_, hi_); ax.set_aspect("equal")
    ax.set_xlabel(f"{a.b_label} PSNR (dB)"); ax.set_ylabel(f"{a.a_label} PSNR (dB)")
    ax.set_title(f"Per slice: {np.mean(pa > pb):.0%} above the line", loc="left")
    style(ax)
    if have_maps:
        ax = axs[0, 1]
        ax.axhline(0, color=MUTED, lw=1); ax.axvline(0, color=MUTED, lw=1)
        ax.scatter(ca - cb, pa - pb, s=14, color=BLUE, edgecolor="white", linewidth=0.6)
        ax.set_xlabel(f"map ceiling gap, {a.a_maps} - {a.b_maps} (dB)")
        ax.set_ylabel(f"PSNR gap, {a.a_label} - {a.b_label} (dB)")
        ax.set_title(f"Gap vs map gap (Spearman {spearman(pa - pb, ca - cb):+.2f})", loc="left")
        style(ax)
        ax = axs[0, 2]
        ax.scatter(ca, pa, s=14, color=BLUE, edgecolor="white", linewidth=0.6,
                   label=f"{a.a_label} ({a.a_maps} maps)")
        ax.scatter(cb, pb, s=14, color=ORANGE, edgecolor="white", linewidth=0.6, marker="s",
                   label=f"{a.b_label} ({a.b_maps} maps)")
        ax.set_xlabel("own maps' ceiling (dB)"); ax.set_ylabel("net PSNR (dB)")
        ax.set_title("Net PSNR vs its own maps", loc="left")
        ax.legend(frameon=False, fontsize=7, loc="lower right")
        style(ax)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(a.out, f"quant.{ext}"), dpi=200)
    print(f"wrote {a.out}/quant.png, table.md, slices.csv")

    # ---- figure rows ----------------------------------------------------------------------------
    if a.rows:
        d = pa - pb
        mean_p = (pa + pb) / 2
        picks, used = [], set()

        def take(order, why):
            for i in order:
                if rows[i]["volume"] not in used:
                    used.add(rows[i]["volume"])
                    picks.append(dict(volume=rows[i]["volume"], slice=int(rows[i]["slice"])))
                    print(f"row: {why:28s} {rows[i]['volume']}:{rows[i]['slice']}  "
                          f"{a.a_label} {pa[i]:.2f}  {a.b_label} {pb[i]:.2f}")
                    return
        typical = np.argsort(np.abs(d - np.median(d)) + np.abs(mean_p - np.median(mean_p)) / 4)
        take(typical, "typical")
        take(np.argsort(-d), f"{a.a_label} biggest win")
        take(np.argsort(d), f"{a.b_label} biggest win")
        take(np.argsort(mean_p), "both worst")
        os.makedirs(os.path.dirname(os.path.abspath(a.rows)), exist_ok=True)
        with open(a.rows, "w") as f:
            json.dump(picks, f, indent=2)
        print(f"wrote {len(picks)} rows -> {a.rows}")


if __name__ == "__main__":
    main()
