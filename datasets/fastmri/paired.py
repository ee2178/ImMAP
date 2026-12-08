"""
Paired fastMRI knee data for GUIDED reconstruction: PDFS main contrast, PD side information.

The pairs are TGVN's patient-level splits (config/knee/guided/splits/{train,val,test}.csv,
copied from sodicksonlab/TGVN data_splits/fastmri; columns `pd,pdfs`). They draw from fastMRI's
multicoil train AND val sets combined, so every file is looked up in each of `kspace_roots`.
Slices are paired BY INDEX within a pair, as TGVN does; pairs whose volumes disagree on slice
count, matrix size or coil count are dropped at construction (and counted), since a guide off
by a slice or on another grid is not side information.

The TARGET (`target`):
  "sense"  (decided 2026-11-05) the OFFLINE SENSE combination of the fully-sampled MAIN k-space,
           `image` = sum_c conj(s_c) c_c, read from `smap_root` -- one h5 per PDFS volume with
           `smaps` (S, C, H, W) and `image` (S, H, W), as scripts/make_espirit_smaps.py writes
           them (torch/espirit_knee_pairs.sbatch: ESPIRiT, ACS 32, from the full k-space). The
           image is scaled by `scale_fac` like the k-space; `smaps` are those maps.
  "rss"    the RSS of the fully-sampled main k-space (TGVN's own target, `reconstruction_rss`),
           complex with zero phase; `smaps` are then a flat unit-RSS PLACEHOLDER.
Either way the offline maps define only the GROUND TRUTH: under the measured protocol the
operator's maps come from the measurement's own ACS (`mri.online_smaps`), and training/recon.py
refuses paired data with simulated k-space or with an operator-map model and no online maps.
  guide    the FULLY-SAMPLED side (PD) k-space, scaled by `side_scale_fac` (None: `scale_fac`,
           the pre-2026-11-06 behaviour). PER-CONTRAST because PD is ~5x brighter than PDFS at
           raw scale: one shared factor left the guide at ~1.7 while the target sat at ~0.33
           (foreground p95; scripts/contrast_histograms.py). The recon loop turns it
           into whatever the model consumes (models with guide_domain "kspace", e.g. TGVN, take
           it as is; image-guided models get its coil combination under the operator's maps).

INTENSITY (`scale_fac` / `side_scale_fac`, or `volume_scales`):
  fixed     every volume times one factor per contrast (scale_fac main, side_scale_fac guide)
  volume    `volume_scales` = scripts/volume_scale_stats.py's JSON: each VOLUME is divided by its
            own statistic -- main by `volume_stat` (default "acs_p95": foreground p95 of the
            ACS-only image, which the measurement itself contains), guide by `side_volume_stat`
            (default "full_p95": the guide is given fully sampled) -- and multiplied by
            `volume_target`. Replaces scale_fac / side_scale_fac. Between-volume level
            differences are most of the slice-to-slice spread; this removes them, so a fixed
            noise range and an absolute bridge tau mean the same on every volume.

Each item is the recon loader's 5-tuple plus the side k-space:

    (kspace, smaps, image, organ_mask, pad_hw, side_kspace)

Sampling follows FastMRIDataset: one item per PAIR with the slice drawn in [start_slice,
end_slice) at __getitem__, or every slice with `enumerate_slices`.
"""

import csv
import json
import os
import random

import h5py
import torch
from torch.utils.data import Dataset, DataLoader

from datasets.registry import register_loader
from operators.fourier import ifftc
from operators.truncate import embedded_size
from physics.object_mask import rss_object_mask

MAIN_ACQ, SIDE_ACQ = "CORPDFS_FBK", "CORPD_FBK"


def read_pairs(csv_path):
    """[(pd_fname, pdfs_fname)] from a TGVN split CSV (header `pd,pdfs`)."""
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or set(rows[0]) != {"pd", "pdfs"}:
        raise ValueError(f"{csv_path}: expected columns 'pd,pdfs'")
    return [(os.path.basename(r["pd"]), os.path.basename(r["pdfs"])) for r in rows]


class PairedKneeDataset(Dataset):
    def __init__(self, split_csv, kspace_roots, scale_fac=5e3, side_scale_fac=None,
                 start_slice=0, end_slice=None,
                 enumerate_slices=False, pad_multiple=1, organ_mask_source="none",
                 organ_mask_kws=None, check_acquisition=True, target="rss", smap_root=None,
                 volume_scales=None, volume_stat="acs_p95", side_volume_stat="full_p95",
                 volume_target=1.0, guide_slices=1, volumes=None):
        # volumes: keep only these PDFS volumes (names with or without .h5), in this order --
        # scripts/dump_eval.py gives every run the same patients this way. None = every pair.
        # guide_slices: N_g side (PD) slices centred on the target slice, as the LGGS paper's
        # guide (arXiv 2610.22643, Sec. III-E). 1 = the same slice only, the batch exactly as
        # before. > 1 adds the OFFLINE maps of those slices (from the target's map file: same
        # session, same coils) to coil-combine them with -- the target slice's online maps do
        # not exist for its neighbours -- so it needs target='sense'. Slices beyond the volume
        # repeat the edge slice.
        guide_slices = int(guide_slices)
        if guide_slices < 1 or guide_slices % 2 == 0:
            raise ValueError(f"guide_slices must be odd and >= 1, got {guide_slices}")
        if guide_slices > 1 and target != "sense":
            raise ValueError("guide_slices > 1 coil-combines the guide slices with the offline "
                             "maps, so it needs target='sense' (smap_root)")
        self.guide_slices = guide_slices
        if target not in ("rss", "sense"):
            raise ValueError(f"target must be 'rss' or 'sense', got {target!r}")
        if target == "sense" and not smap_root:
            raise ValueError("target='sense' needs smap_root: the offline maps + SENSE images "
                             "(torch/espirit_knee_pairs.sbatch writes them)")
        if organ_mask_source not in ("none", "rss", "smaps"):
            raise ValueError(f"organ_mask_source must be 'none', 'rss' or 'smaps', got "
                             f"{organ_mask_source!r}")
        if organ_mask_source == "smaps" and target != "sense":
            raise ValueError("organ_mask_source='smaps' needs the offline maps (target='sense')")
        self.target, self.smap_root = target, smap_root
        self.roots = [kspace_roots] if isinstance(kspace_roots, str) else list(kspace_roots)
        self.scale_fac = float(scale_fac)
        self.side_scale_fac = float(scale_fac if side_scale_fac is None else side_scale_fac)
        self.start_slice, self.end_slice = int(start_slice), end_slice
        self.pad_multiple = int(pad_multiple)
        self.organ_mask_source = organ_mask_source
        self.organ_mask_kws = dict(organ_mask_kws or {})

        self.pairs, dropped, missing = [], [], []
        for pd_name, pdfs_name in read_pairs(split_csv):
            pd_path, pdfs_path = self._find(pd_name), self._find(pdfs_name)
            with h5py.File(pd_path, "r") as a, h5py.File(pdfs_path, "r") as b:
                ka, kb = a["kspace"].shape, b["kspace"].shape
                if check_acquisition:
                    acq = (a.attrs.get("acquisition", ""), b.attrs.get("acquisition", ""))
                    if acq != (SIDE_ACQ, MAIN_ACQ):
                        raise ValueError(f"{pd_name}/{pdfs_name}: acquisitions {acq}, expected "
                                         f"({SIDE_ACQ!r}, {MAIN_ACQ!r}) -- pd column = side")
            if ka != kb:
                dropped.append((pd_name, pdfs_name, ka, kb))
                continue
            map_path = None
            if target == "sense":
                map_path = os.path.join(smap_root, pdfs_name)
                if not os.path.exists(map_path):
                    missing.append(pdfs_name)
                    continue
                with h5py.File(map_path, "r") as m:
                    if m["smaps"].shape != kb or m["image"].shape != (kb[0],) + kb[2:]:
                        raise ValueError(f"{map_path}: smaps {m['smaps'].shape} / image "
                                         f"{m['image'].shape} do not match the k-space {kb}")
            self.pairs.append((pd_path, pdfs_path, int(ka[0]), map_path))
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} PDFS volume(s) of {os.path.basename(split_csv)} have no offline "
                f"maps in {smap_root}, e.g. {missing[:3]}: run torch/espirit_knee_pairs.sbatch")
        self.dropped = dropped
        if volumes is not None:
            by_name = {os.path.splitext(os.path.basename(p[1]))[0]: p for p in self.pairs}
            want = [os.path.splitext(os.path.basename(str(v)))[0] for v in volumes]
            absent = [v for v in want if v not in by_name]
            if absent:
                raise ValueError(f"{len(absent)} requested volume(s) are not usable PDFS volumes "
                                 f"of {os.path.basename(split_csv)}, e.g. {absent[:3]}")
            self.pairs = [by_name[v] for v in want]
        self.volume_scales = None
        if volume_scales:
            with open(volume_scales) as f:
                vols = json.load(f)["volumes"]
            scales, absent = [], []
            for pd_path, pdfs_path, _, _ in self.pairs:
                a, b = os.path.basename(pdfs_path), os.path.basename(pd_path)
                if a not in vols or b not in vols:
                    absent.append(a if a not in vols else b)
                    continue
                scales.append((float(volume_target) / vols[a][volume_stat],
                               float(volume_target) / vols[b][side_volume_stat]))
            if absent:
                raise KeyError(f"{len(absent)} volume(s) of {os.path.basename(split_csv)} are not "
                               f"in {volume_scales}, e.g. {absent[:3]}: rerun "
                               f"scripts/volume_scale_stats.py over this split")
            self.volume_scales = scales                     # [(main, side)] per pair
        if dropped:
            print(f"[fastmri_paired] {os.path.basename(split_csv)}: dropped {len(dropped)} of "
                  f"{len(dropped) + len(self.pairs)} pairs whose PD/PDFS k-space shapes differ "
                  f"(first: {dropped[0]})")
        if not self.pairs:
            raise ValueError(f"no usable pairs in {split_csv}")

        self.index = [(i, None) for i in range(len(self.pairs))]
        if enumerate_slices:
            self.index = []
            for i, (_, _, n, _) in enumerate(self.pairs):
                hi = n if self.end_slice is None else min(int(self.end_slice), n)
                self.index += [(i, s) for s in range(min(self.start_slice, hi), hi)]

    def _find(self, name):
        for r in self.roots:
            p = os.path.join(r, name)
            if os.path.exists(p):
                return p
        raise FileNotFoundError(f"{name} is in none of {self.roots}")

    def __len__(self):
        return len(self.index)

    @property
    def files(self):
        """The PDFS (target) volume file names, one per pair -- what scripts/dump_eval.py reads
        to resolve its volume list, and what `volumes=` and `item_id` name."""
        return [os.path.basename(p[1]) for p in self.pairs]

    def item_id(self, idx):
        i, sl = self.index[idx]
        if sl is None:
            raise RuntimeError("item_id() needs enumerate_slices=True")
        return os.path.splitext(os.path.basename(self.pairs[i][1]))[0], int(sl)

    def _slice(self, n):
        lo = min(self.start_slice, n - 1)
        hi = n if self.end_slice is None else min(int(self.end_slice), n)
        return lo if hi <= lo else random.randint(lo, hi - 1)

    def __getitem__(self, idx):
        i, sl = self.index[idx]
        pd_path, pdfs_path, n, map_path = self.pairs[i]
        sl = self._slice(n) if sl is None else sl
        main_fac, side_fac = (self.scale_fac, self.side_scale_fac) \
            if self.volume_scales is None else self.volume_scales[i]
        with h5py.File(pdfs_path, "r") as f:
            kspace = torch.from_numpy(f["kspace"][sl]) * main_fac
        side_smaps = None
        if self.guide_slices == 1:
            with h5py.File(pd_path, "r") as f:
                side = torch.from_numpy(f["kspace"][sl]) * side_fac
        else:
            h = self.guide_slices // 2
            js = [min(max(sl + o, 0), n - 1) for o in range(-h, h + 1)]   # edge slices repeat
            with h5py.File(pd_path, "r") as f:
                side = torch.stack([torch.from_numpy(f["kspace"][j]) for j in js]) * side_fac
            with h5py.File(map_path, "r") as f:
                side_smaps = torch.stack([torch.from_numpy(f["smaps"][j]) for j in js]
                                         ).to(torch.complex64)

        C, H, W = kspace.shape
        # the RSS image only when something reads it (the rss target, the rss organ mask): it is
        # a full multicoil FFT, ~26 of a ~94 ms item (2026-12-07, .claude_bench/bench_loader.py)
        rss = None
        if self.target == "rss" or self.organ_mask_source == "rss":
            rss = ifftc(kspace).abs().pow(2).sum(dim=0, keepdim=True).sqrt()  # (1, H, W)
        if self.target == "sense":
            with h5py.File(map_path, "r") as f:
                smaps = torch.from_numpy(f["smaps"][sl]).to(torch.complex64)
                image = (torch.from_numpy(f["image"][sl])[None] * main_fac
                         ).to(torch.complex64)
        else:
            image = rss.to(torch.complex64)
            smaps = torch.full((C, H, W), C ** -0.5, dtype=torch.complex64)   # placeholder
        if self.organ_mask_source == "none":
            organ = torch.ones((1, H, W), dtype=torch.bool)
        elif self.organ_mask_source == "smaps":
            organ = smaps.abs().sum(dim=0, keepdim=True) > 0                  # map support
        else:
            organ = rss_object_mask(rss, **self.organ_mask_kws)
        pad_hw = torch.tensor(embedded_size((H, W), self.pad_multiple), dtype=torch.long)
        if side_smaps is not None:
            # (G, C, H, W) side k-space and its maps: training/recon.py::_guide combines them
            return kspace, smaps, image, organ, pad_hw, side, side_smaps
        return kspace, smaps, image, organ, pad_hw, side


@register_loader("fastmri_paired")
def get_paired_knee_loader(split_csv, kspace_roots, batch_size=1, shuffle=True, drop_last=True,
                           scale_fac=5e3, side_scale_fac=None, start_slice=0, end_slice=None,
                           enumerate_slices=False,
                           pad_multiple=1, organ_mask_source="none", organ_mask_kws=None,
                           check_acquisition=True, num_workers=8, task="recon", target="rss",
                           smap_root=None, volume_scales=None, volume_stat="acs_p95",
                           side_volume_stat="full_p95", volume_target=1.0, guide_slices=1,
                           volumes=None):
    """`task` is accepted (the recon configs carry it) and must be "recon"."""
    if task != "recon":
        raise ValueError(f"fastmri_paired serves recon batches only, got task={task!r}")
    ds = PairedKneeDataset(split_csv, kspace_roots, scale_fac=scale_fac,
                           side_scale_fac=side_scale_fac, start_slice=start_slice, end_slice=end_slice,
                           enumerate_slices=enumerate_slices, pad_multiple=pad_multiple,
                           organ_mask_source=organ_mask_source, organ_mask_kws=organ_mask_kws,
                           check_acquisition=check_acquisition, target=target,
                           smap_root=smap_root, volume_scales=volume_scales,
                           volume_stat=volume_stat, side_volume_stat=side_volume_stat,
                           volume_target=volume_target, guide_slices=guide_slices,
                           volumes=volumes)
    num_workers = int(num_workers)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last,
                      num_workers=num_workers, pin_memory=True,
                      persistent_workers=num_workers > 0,
                      **({"prefetch_factor": 4} if num_workers > 0 else {}))
