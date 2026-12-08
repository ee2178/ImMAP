# -*- coding: utf-8 -*-
"""Guided reconstruction plumbing: the paired knee loader, the TGVN port, and train_recon's guide
path (datasets/fastmri/paired.py, models/tgvn/, training/recon.py, scripts/
make_guided_recon_configs.py), on synthetic PD/PDFS h5 pairs.

Run with `python -m tests.test_guided_recon` or pytest.

Pinned:
  * the loader pairs by index, drops shape-mismatched pairs, checks acquisitions (pd = side),
    returns the RSS target and the side k-space;
  * the vendored TGVN differs from upstream only in its import block;
  * TGVN gets the side K-SPACE, LGGS the side IMAGE under the operator's maps, an unguided net
    on paired data gets nothing -- and train_recon runs end to end with each;
  * the refusals: simulated k-space or operator-map models without online maps on paired data,
    a guided model without side data;
  * the generator's LGGS point equals lggs_defaults(), and every config key reaches train_recon.

Runs locally on torch 1.12 with stubs (no flex attention / torchvision / wandb, and no LAPACK --
TGVN's Cholesky normalization of its (B, 2, 2) covariances then uses the closed-form 2x2 factor,
which is DIFFERENTIABLE like the real one: a numpy stand-in hid an autograd bug once, see
test_cond_plane_backward).
"""
import inspect
import json
import math
import os
import subprocess
import sys
import tempfile
import types

import h5py
import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

if "weights_only" not in inspect.signature(torch.load).parameters:
    _torch_load = torch.load
    torch.load = lambda *a, **k: _torch_load(*a, **{n: v for n, v in k.items() if n != "weights_only"})
try:
    import torch.nn.attention.flex_attention  # noqa: F401
except ImportError:
    _m = types.ModuleType("torch.nn.attention")
    _m.__path__ = []
    _f = types.ModuleType("torch.nn.attention.flex_attention")
    _f.flex_attention = _f.create_block_mask = lambda *a, **k: None
    _m.flex_attention = _f
    sys.modules["torch.nn.attention"] = _m
    sys.modules["torch.nn.attention.flex_attention"] = _f
sys.modules.setdefault("nibabel", types.ModuleType("nibabel"))
try:
    import torchvision.utils  # noqa: F401
except ImportError:
    _tv, _tvu = types.ModuleType("torchvision"), types.ModuleType("torchvision.utils")
    _tvu.make_grid = lambda t, nrow=8, **k: t[0] if t.ndim == 4 else t
    _tvu.save_image, _tv.utils = (lambda *a, **k: None), _tvu
    sys.modules["torchvision"], sys.modules["torchvision.utils"] = _tv, _tvu
try:
    import wandb as _wandb_mod  # noqa: F401
    _have_wandb = hasattr(_wandb_mod, "Image")
except ImportError:
    _have_wandb = False
if not _have_wandb:
    _w = types.ModuleType("wandb")
    _w.Image = lambda data, **kw: ("image", tuple(np.shape(data)))
    sys.modules["wandb"] = _w
sys.modules.setdefault("lpips", types.ModuleType("lpips"))
try:
    import training  # noqa: F401
except Exception:                       # noqa: BLE001
    for _k in [k for k in sys.modules if k == "training" or k.startswith("training.")]:
        del sys.modules[_k]
    _pkg = types.ModuleType("training")
    _pkg.__path__ = [os.path.join(REPO, "training")]
    sys.modules["training"] = _pkg

try:                                    # `datasets/__init__` imports every loader; skip it locally
    import datasets  # noqa: F401
except Exception:                       # noqa: BLE001
    for _k in [k for k in sys.modules if k == "datasets" or k.startswith("datasets.")]:
        del sys.modules[_k]
    _dpkg = types.ModuleType("datasets")
    _dpkg.__path__ = [os.path.join(REPO, "datasets")]
    sys.modules["datasets"] = _dpkg

try:                                    # local torch builds without LAPACK
    torch.linalg.cholesky(torch.eye(2).expand(1, 2, 2))
except RuntimeError:
    def _chol(A):
        if A.shape[-2:] != (2, 2):
            return torch.from_numpy(np.linalg.cholesky(A.detach().cpu().numpy())).to(A)
        l11 = A[..., 0, 0].sqrt()                 # closed form, differentiable, as LAPACK's is
        l21 = A[..., 1, 0] / l11
        l22 = (A[..., 1, 1] - l21 ** 2).sqrt()
        z = torch.zeros_like(l11)
        return torch.stack([torch.stack([l11, z], -1), torch.stack([l21, l22], -1)], -2)

    def _inv(A):
        if A.shape[-2:] != (2, 2):
            return torch.from_numpy(np.linalg.inv(A.detach().cpu().numpy())).to(A)
        a, b, c, d = A[..., 0, 0], A[..., 0, 1], A[..., 1, 0], A[..., 1, 1]
        det = a * d - b * c
        return torch.stack([torch.stack([d, -b], -1), torch.stack([-c, a], -1)], -2)             / det[..., None, None]
    torch.linalg.cholesky, torch.linalg.inv = _chol, _inv
    def _qr(A, mode="reduced"):
        q, r = np.linalg.qr(A.detach().cpu().numpy(), mode=mode)
        return torch.from_numpy(q).to(A), torch.from_numpy(r).to(A)
    torch.linalg.qr = _qr

from datasets.fastmri.paired import PairedKneeDataset, get_paired_knee_loader  # noqa: E402
from models.tgvn import TGVN                                                   # noqa: E402
from operators import FFT2D, Mask, Sense                                       # noqa: E402
from operators.fourier import fftc, ifftc                                      # noqa: E402
from physics.mask import get_mask_cached                                       # noqa: E402
import training.recon as tr                                                    # noqa: E402

S, C, H, W = 4, 4, 32, 32
TINY_TGVN = dict(num_cascades=2, sens_chans=4, sens_pools=2, chans=4, pools=2)


def _smooth_maps(seed=7):
    """Smooth unit-RSS coil maps: shared by every synthetic volume, so the tests can hand the
    TRUE maps to code paths that would estimate them online."""
    g = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W), indexing="ij")
    sm = []
    for c in range(C):
        a = 2 * np.pi * c / C
        sm.append(np.exp(-((yy - 0.7 * np.sin(a)) ** 2 + (xx - 0.7 * np.cos(a)) ** 2))
                  * np.exp(1j * (g.random() * 2 * np.pi + yy * c)))
    sm = np.stack(sm)
    return (sm / np.sqrt((np.abs(sm) ** 2).sum(0, keepdims=True))).astype(np.complex64)


MAPS = _smooth_maps()


def _vol(g):
    yy, xx = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W), indexing="ij")
    disk = ((yy ** 2 + xx ** 2) < 0.6).astype(np.float32)
    img = disk[None] * (0.5 + 0.5 * g.random((S, H, W)))
    sm = MAPS
    coils = sm[None] * img[:, None]
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(coils, axes=(-2, -1)), norm="ortho"),
                           axes=(-2, -1)).astype(np.complex64), sm.astype(np.complex64)


def make_data(root, n_pairs=3, bad_pair=True, swap=False):
    """n_pairs PD/PDFS volumes (+ one shape-mismatched pair) and a TGVN-style CSV."""
    g = np.random.default_rng(0)
    rows, maps = [], {}
    for i in range(n_pairs + int(bad_pair)):
        pd_name, fs_name = f"pd{i}.h5", f"pdfs{i}.h5"
        for name, acq in ((pd_name, "CORPD_FBK"), (fs_name, "CORPDFS_FBK")):
            k, sm = _vol(g)
            if bad_pair and i == n_pairs and acq == "CORPD_FBK":
                k = k[:, :, :, :-2]                       # different matrix size
            with h5py.File(os.path.join(root, name), "w") as f:
                f.create_dataset("kspace", data=k)
                f.attrs["acquisition"] = ("CORPDFS_FBK" if acq == "CORPD_FBK" else
                                          "CORPD_FBK") if swap else acq
            maps[name] = sm
        rows.append((pd_name, fs_name))
    csv = os.path.join(root, "split.csv")
    with open(csv, "w") as f:
        f.write("pd,pdfs\n" + "".join(f"{a},{b}\n" for a, b in rows))
    return csv, maps


def make_maps(root, out):
    """Offline maps + SENSE images for every PDFS file in `root`, laid out as
    scripts/make_espirit_smaps.py writes them (smaps (S, C, H, W), image (S, H, W))."""
    os.makedirs(out, exist_ok=True)
    for name in sorted(os.listdir(root)):
        if not name.startswith("pdfs"):
            continue
        with h5py.File(os.path.join(root, name), "r") as f:
            k = torch.from_numpy(f["kspace"][()])
        sm = torch.from_numpy(MAPS)[None].expand(k.shape[0], -1, -1, -1)
        img = (sm.conj() * ifftc(k)).sum(dim=1)
        with h5py.File(os.path.join(out, name), "w") as f:
            f.create_dataset("smaps", data=sm.numpy())
            f.create_dataset("image", data=img.numpy())
    return out


def raises(exc, fn, needle=""):
    try:
        fn()
    except exc as e:
        assert needle in str(e), f"{needle!r} not in {e}"
        return
    raise AssertionError(f"{exc.__name__} not raised")


class Spy(torch.nn.Module):
    """Wraps a net and records the guide each forward received."""
    def __init__(self, net):
        super().__init__()
        self.net, self.guides = net, []
        for a in ("guided", "guide_domain", "uses_operator_smaps", "pad_stride"):
            if hasattr(net, a):
                setattr(self, a, getattr(net, a))

    def forward(self, y, E=None, sigma=None, guide=None):
        self.guides.append(None if guide is None else tuple(guide.shape))
        return self.net(y, E=E, sigma=sigma) if guide is None else \
            self.net(y, E=E, sigma=sigma, guide=guide)


class FakeWandb:
    """Records every wandb.log call; images arrive through the module stub (or real wandb)."""
    def __init__(self):
        self.calls = []

    def log(self, d, step=None):
        self.calls.append(d)

    def last(self, key):
        return [c[key] for c in self.calls if key in c][-1]


def _raw_image(data, caption=None, **_):
    """Stands in for visualization.wandb_image.wandb_image: keeps the panel and caption."""
    return data, caption


tr.wandb_image = _raw_image             # both loops log panels through their own import
import training.i2sb_recon as _tir      # noqa: E402
_tir.wandb_image = _raw_image


def panel_tiles(img):
    """(tiles, caption) of a logged recon_panel strip: W-wide tiles, 2-px separators."""
    panel, caption = img
    return (panel.shape[-1] + 2) // (W + 2), caption


def run_recon(net, csv, root, d, data=None, **mri):
    loader = lambda: get_paired_knee_loader(csv, [root], batch_size=1, shuffle=False,
                                            drop_last=False, scale_fac=1.0, start_slice=1,
                                            end_slice=3, num_workers=0, **(data or {}))
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    kw = dict(R=4, acs_lines=4, kspace_type="measurement_awgn", noise_std=(0.0, 0.01),
              val_noise_std=0.005, val_seed=0, loss_type="magnitude-nl1-nl2", num_epochs=1,
              steps_per_epoch=2, val_every_epochs=1, save_dir=d)
    kw.update(mri)
    wb = FakeWandb()
    tr.train_recon(net, opt, None, loader(), loader(), "cpu", wandb=wb, **kw)
    return wb


# ---------------------------------------------------------------------------------------------
def test_dump_eval_i2sb_recon_runs_the_sampler_with_and_without_cg():
    """scripts/dump_eval.py on an i2sb_recon run (evaluation/tasks.py::i2sb_recon): the full
    reverse-bridge sampler at the run's settings, the bridge started at the guide; the CG
    (I2SB-Recon) recon is `recon`, the plain sampler on the same bridge noise `recon_nodc`, each
    with its metrics; the sampler settings in the attrs; and two dumps of one run agree exactly
    (the bridge noise is seeded per slice from the dump's generator)."""
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import argparse
    import dump_eval as de
    import physics.online_smaps as osm
    from evaluation.metrics import build_metrics
    from models.sb_recon_unet import SBReconUnet

    tau, n_points = 0.1, 100
    with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as out:
        csv, _ = make_data(root)
        smap_root = make_maps(root, os.path.join(root, "maps"))
        cfg = {"task": "i2sb_recon", "model": {"type": "SBReconUnet"},
               "data": {"val": {"name": "fastmri_paired", "split_csv": csv,
                                "kspace_roots": [root], "scale_fac": 1.0, "start_slice": 1,
                                "end_slice": 2, "target": "sense", "smap_root": smap_root,
                                "organ_mask_source": "smaps", "batch_size": 1,
                                "num_workers": 0}},
               "mri": {"R": 4, "acs_lines": 4, "kspace_type": "measurement_awgn",
                       "online_smaps": "espirit", "guide_R": 1},
               "training": {"val_kspace_type": "measurement_awgn", "use_organ_mask": True,
                            "val_noise_std": 0.0},
               "i2sb": {"kind": "brownian", "tau": tau, "n_points": n_points,
                        "x1_source": "guide", "guide_maps": "operator", "val_nfe": 3,
                        "dc_iters": 7, "dc_lam": 7e-5, "support_thresh": None}}
        vols = de.resolve_volumes(cfg["data"]["val"], None, 2)
        args = argparse.Namespace(slices="1:3", workers=0, seed=0, limit=None,
                                  ckpt="net_bestval.ckpt")
        metrics = build_metrics(["psnr"])
        real = osm.online_smaps
        osm.online_smaps = lambda y, mask, **kw: torch.full_like(y, C ** -0.5)
        try:
            for name, cx1 in (("sb_R4", False), ("sb_x1_R4", True)):
                torch.manual_seed(0)
                net = SBReconUnet(cond_x1=cx1, model_channels=32, num_res_blocks=1,
                                  channel_mult=(1, 2), attention_resolutions=(), image_size=H,
                                  num_head_channels=32, kind="brownian", tau=tau,
                                  n_points=n_points).eval()
                with torch.no_grad():                   # a live output head (ADM zero-inits it)
                    last = [m for m in net.modules() if isinstance(m, torch.nn.Conv2d)][-1]
                    last.weight.normal_(std=0.01)
                for rep in ("eval_dump", "again"):
                    d = os.path.join(out, name)
                    n = de.dump_run(d, cfg, net, 1, 7, args, vols, metrics, 0.0,
                                    os.path.join(d, rep))
                    assert n == 4, (name, n)
        finally:
            osm.online_smaps = real

        for name in ("sb_R4", "sb_x1_R4"):
            for v in vols:
                p = os.path.join(out, name, "eval_dump", v + ".h5")
                with h5py.File(p) as f, h5py.File(p.replace("eval_dump", "again")) as g:
                    for ds in ("reference", "recon", "recon_nodc", "zero_filled", "guide",
                               "bridge_start", "organ_mask", "sampling_mask", "psnr_slice",
                               "psnr_nodc_slice"):
                        assert ds in f, (name, v, ds)
                    assert f.attrs["task"] == "i2sb_recon" and f.attrs["images_masked"]
                    assert (f.attrs["nfe"], f.attrs["dc_iters"], f.attrs["sampler"]) == \
                        (3, 7, "i2sb_recon")
                    # the bridge starts at the (fully sampled) guide under the operator's maps
                    assert np.allclose(f["bridge_start"][()], f["guide"][()], atol=1e-5)
                    # CG changes the recon; the same run dumped twice is bit-identical
                    assert not np.allclose(f["recon"][()], f["recon_nodc"][()])
                    assert np.array_equal(f["recon"][()], g["recon"][()])
                    assert np.array_equal(f["recon_nodc"][()], g["recon_nodc"][()])


def test_vendored_tgvn_differs_from_upstream_only_in_imports():
    up = os.path.join(os.path.dirname(REPO), "TGVN", "src", "tgvn", "models.py")
    if not os.path.exists(up):
        print("    (skipped: no TGVN checkout beside the repo)")
        return
    ours = open(os.path.join(REPO, "models", "tgvn", "_upstream.py")).read().splitlines()
    ours = [l for l in ours if not l.startswith("#")]
    theirs = open(up).read().splitlines()
    assert len(ours) == len(theirs)
    diff = [(a, b) for a, b in zip(ours, theirs) if a != b]
    assert len(diff) == 2 and all(b.startswith("from fastmri") for _, b in diff), diff


def test_loader_pairs_drops_and_checks():
    with tempfile.TemporaryDirectory() as root:
        csv, _ = make_data(root)
        ds = PairedKneeDataset(csv, root, start_slice=1, end_slice=3)
        assert len(ds) == 3 and len(ds.dropped) == 1
        k, sm, img, organ, pad_hw, side = ds[0]
        assert k.shape == side.shape == (C, H, W) and img.shape == (1, H, W)
        assert torch.allclose(img.real, ifftc(k).abs().pow(2).sum(0, keepdim=True).sqrt())
        assert torch.allclose(sm.abs().pow(2).sum(0), torch.ones(H, W))   # flat placeholder
        assert organ.all() and pad_hw.tolist() == [H, W]
        en = PairedKneeDataset(csv, root, start_slice=1, end_slice=3, enumerate_slices=True)
        assert len(en) == 6 and en.item_id(1) == ("pdfs0", 2)
    with tempfile.TemporaryDirectory() as root:
        csv, _ = make_data(root, bad_pair=False, swap=True)
        raises(ValueError, lambda: PairedKneeDataset(csv, root), "pd column = side")


def test_loader_scales_each_contrast_by_its_own_factor():
    """side_scale_fac scales the guide (PD) alone; None keeps the shared factor."""
    with tempfile.TemporaryDirectory() as root:
        csv, _ = make_data(root)
        kw = dict(start_slice=1, end_slice=3, enumerate_slices=True)
        base = PairedKneeDataset(csv, root, scale_fac=1.0, **kw)[1]
        shared = PairedKneeDataset(csv, root, scale_fac=3.0, **kw)[1]
        split = PairedKneeDataset(csv, root, scale_fac=3.0, side_scale_fac=0.5, **kw)[1]
        close = lambda a, b: torch.allclose(a, b, atol=1e-5)               # noqa: E731
        assert close(shared[0], 3 * base[0]) and close(shared[5], 3 * base[5])
        assert close(split[0], 3 * base[0]) and close(split[2], 3 * base[2])
        assert close(split[5], 0.5 * base[5])


def test_loader_offline_sense_target():
    with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as mroot:
        csv, _ = make_data(root)
        make_maps(root, mroot)
        ds = PairedKneeDataset(csv, root, scale_fac=2.0, start_slice=1, end_slice=3,
                               enumerate_slices=True, target="sense", smap_root=mroot,
                               organ_mask_source="smaps")
        k, sm, img, organ, _, _ = ds[1]                                   # pdfs0, slice 2
        with h5py.File(os.path.join(mroot, "pdfs0.h5"), "r") as f:
            want = torch.from_numpy(f["image"][2])[None] * 2.0
        assert torch.allclose(img, want)                                  # stored, scaled
        assert torch.allclose(sm, torch.from_numpy(MAPS))                 # real maps
        assert torch.equal(organ, sm.abs().sum(0, keepdim=True) > 0)      # map support
        rss = ifftc(k).abs().pow(2).sum(0, keepdim=True).sqrt()
        assert not torch.allclose(img.abs(), rss)                         # not the RSS
        raises(ValueError, lambda: PairedKneeDataset(csv, root, target="sense"), "smap_root")
        raises(ValueError, lambda: PairedKneeDataset(csv, root, organ_mask_source="smaps"),
               "offline maps")
        os.remove(os.path.join(mroot, "pdfs1.h5"))
        raises(FileNotFoundError, lambda: PairedKneeDataset(csv, root, target="sense",
                                                            smap_root=mroot), "pdfs1.h5")


def test_train_recon_on_the_sense_target():
    with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as mroot,             tempfile.TemporaryDirectory() as d:
        csv, _ = make_data(root)
        make_maps(root, mroot)
        spy = Spy(TGVN(**TINY_TGVN))
        wb = run_recon(spy, csv, root, d, data=dict(target="sense", smap_root=mroot))
        assert spy.guides and os.path.exists(os.path.join(d, "net.ckpt"))
        assert any("val/psnr" in c for c in wb.calls)


def test_tgvn_on_operator_maps_uses_online_estimate():
    """The shipped TGVN cells (use_smaps + cond_sigma) train on the operator's ONLINE maps: the
    loop must estimate them, and refuse without online_smaps."""
    import physics.online_smaps as osm
    with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as mroot,             tempfile.TemporaryDirectory() as d:
        csv, _ = make_data(root)
        make_maps(root, mroot)
        net = TGVN(use_smaps=True, cond_sigma=True, **TINY_TGVN)
        assert net.uses_operator_smaps and net.net.sens_net is None
        data = dict(target="sense", smap_root=mroot)
        raises(ValueError, lambda: run_recon(net, csv, root, d, data=data), "online")
        calls = []
        real = osm.online_smaps
        osm.online_smaps = lambda y, mask, **kw: (calls.append(1),
                                                  torch.from_numpy(MAPS)[None].expand_as(y))[1]
        try:
            wb = run_recon(net, csv, root, d, data=data, online_smaps="espirit")
        finally:
            osm.online_smaps = real
        assert calls and any("val/psnr" in c for c in wb.calls)


def test_tgvn_adapter_guided_and_baseline():
    with tempfile.TemporaryDirectory() as root:
        csv, _ = make_data(root)
        k, _, _, _, _, side = PairedKneeDataset(csv, root)[0]
    k, side = k[None], side[None]
    mask = get_mask_cached(k[:, :1], R=4, acs_lines=4, mode="uniform")
    E = Mask(mask) @ FFT2D() @ Sense(torch.ones(1, C, H, W, dtype=torch.complex64))
    y = mask * k
    out, _ = TGVN(**TINY_TGVN)(y, E=E, guide=side)
    assert out.shape == (1, 1, H, W) and not out.is_complex() and (out >= 0).all()
    raises(ValueError, lambda: TGVN(**TINY_TGVN)(y, E=E), "side k-space")
    base = TGVN(guided=False, **TINY_TGVN)
    assert base(y, E=E)[0].shape == (1, 1, H, W)
    raises(ValueError, lambda: base(y, E=E, guide=side), "no-side-information")


def test_guide_routing():
    k = torch.randn(1, C, H, W, dtype=torch.complex64)
    sm = torch.randn(1, C, H, W, dtype=torch.complex64)
    from operators.truncate import Truncate
    T = Truncate((H, W), (H, W))
    assert tr._guide(TGVN(**TINY_TGVN), k, sm, T, "cpu") is k                    # k-space
    assert tr._guide(TGVN(guided=False, **TINY_TGVN), k, sm, T, "cpu") is None   # baseline
    img_net = types.SimpleNamespace(forward=lambda y, guide=None, E=None, sigma=None: None)
    g = tr._guide(img_net, k, sm, T, "cpu")
    assert torch.allclose(g, Sense(sm).adjoint(ifftc(k)))                        # side image
    raises(ValueError, lambda: tr._guide(img_net, None, sm, T, "cpu"), "no side information")
    unguided = types.SimpleNamespace(forward=lambda y, E=None, sigma=None: None)
    assert tr._guide(unguided, k, sm, T, "cpu") is None
    raises(ValueError, lambda: tr._check_paired(unguided, "simulated", "espirit"), "simulated")
    raises(ValueError, lambda: tr._check_paired(unguided, "measurement_awgn", None), "online")
    tr._check_paired(TGVN(**TINY_TGVN), "measurement_awgn", None)       # own maps: fine


def test_train_recon_end_to_end_tgvn_and_baseline():
    with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as d:
        csv, _ = make_data(root)
        spy = Spy(TGVN(**TINY_TGVN))
        run_recon(spy, csv, root, d)
        assert spy.guides and all(g == (1, C, H, W) for g in spy.guides), spy.guides
        assert os.path.exists(os.path.join(d, "net.ckpt"))
        spy0 = Spy(TGVN(guided=False, **TINY_TGVN))
        run_recon(spy0, csv, root, d)
        assert spy0.guides and all(g is None for g in spy0.guides)


def test_e2evarnet_maps_cell_trains_on_the_operator_maps():
    """e2evarnet_maps: the grid's E2E-VarNet with use_smaps / output "sense" -- no sensitivity
    network, the operator's (online) maps in every cascade, a complex SENSE output -- and it trains
    on the paired data like the unrolled nets."""
    from models import build_model
    import physics.online_smaps as osm
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import make_guided_recon_configs as gen
    with tempfile.TemporaryDirectory() as out:
        subprocess.run([sys.executable, os.path.join(REPO, "scripts", "make_guided_recon_configs.py"),
                        "--out", out, "--models", "e2evarnet_maps"], check=True, cwd=REPO,
                       stdout=subprocess.DEVNULL)
        with open(os.path.join(out, "knee", "guided", "e2evarnet_maps_R8.json")) as f:
            cfg = json.load(f)
    p = cfg["model"]["params"]
    assert cfg["model"]["type"] == "E2EVarNet" and p["use_smaps"] and p["output"] == "sense"
    assert p["num_cascades"] == 12 and "own" not in cfg["model"]["_comment"]
    assert cfg["mri"]["online_smaps"] == "espirit"
    assert "use_smaps" not in (gen.MODELS["e2evarnet"].get("model_params") or {})
    small = dict(p, num_cascades=2, chans=4, pools=2, sens_chans=4, sens_pools=2)
    net = build_model({"model": {"type": "E2EVarNet", "params": small}})
    assert net.uses_operator_smaps and not net.returns_magnitude and net.net.sens_net is None
    seen = []
    real = osm.online_smaps
    osm.online_smaps = lambda y, mask, **kw: torch.full_like(y, C ** -0.5)
    try:
        orig = net.forward
        net.forward = lambda y, E=None, sigma=None, **k: (seen.append(orig(y, E=E, sigma=sigma))
                                                           or seen[-1])
        with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as d:
            csv, _ = make_data(root)
            wb = run_recon(net, csv, root, d, online_smaps="espirit")
    finally:
        osm.online_smaps = real
    assert seen and all(torch.is_complex(o[0]) for o in seen)
    assert math.isfinite(float(wb.last("val/psnr")))


def test_train_recon_end_to_end_e2evarnet_baseline():
    """The e2evarnet cell (2026-11-25): the published E2E-VarNet trains on the paired PDFS data as
    an UNGUIDED baseline -- never handed the guide, its own maps (it asks for no online ones, so
    none are configured here), the grid's varnet block in the generated config."""
    from models.e2evarnet import E2EVarNet
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import make_guided_recon_configs as gen
    with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as d:
        csv, _ = make_data(root)
        net = E2EVarNet(acs_lines="mask", **TINY_TGVN)
        assert not net.uses_operator_smaps and net.returns_magnitude
        assert tr._wants_guide(net) is False       # the routing training applies to the real net
        spy = Spy(net)
        spy.guided = False                         # Spy's own forward has a `guide` arg: mirror it
        wb = run_recon(spy, csv, root, d)
        assert spy.guides and all(g is None for g in spy.guides), spy.guides
        assert os.path.exists(os.path.join(d, "net.ckpt"))
        assert any("val/psnr" in c for c in wb.calls), wb.calls
    spec = gen.MODELS["e2evarnet"]
    assert (spec["task"], spec["guided"], spec["grid_base"], spec["model"]) == \
        ("recon", False, "varnet", None)
    assert "e2evarnet" in gen.DEFAULT_MODELS


def test_train_recon_end_to_end_lggs_gets_the_side_image():
    from models.guided_lpds import LGGSNet
    import physics.online_smaps as osm
    with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as d:
        csv, maps = make_data(root)
        real = osm.online_smaps
        osm.online_smaps = lambda y, mask, **kw: torch.full_like(y, C ** -0.5)  # no LAPACK here
        try:
            net = LGGSNet(K=2, M=8, P=3, s=2, Mh=4, guide_window=3, attn_backend="gather")
            spy = Spy(net)
            run_recon(spy, csv, root, d, online_smaps="espirit")
        finally:
            osm.online_smaps = real
        assert spy.guides and all(g == (1, 1, H, W) for g in spy.guides), spy.guides


def test_train_recon_end_to_end_guide_split_learned_maps():
    """The g1 learned-maps control through train_recon: a guided GuideSplit with sens_net takes
    the (fully-sampled) side k-space, trains and validates."""
    from models.guide_split import GuideSplitNet
    import physics.online_smaps as osm
    with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as d:
        csv, maps = make_data(root)
        real = osm.online_smaps
        osm.online_smaps = lambda y, mask, **kw: torch.full_like(y, C ** -0.5)  # no LAPACK here
        try:
            net = GuideSplitNet(K=2, M=8, Ms=6, P=5, s=2, Mh=4, guide_window=5, k_Mh=4,
                                sens_net=dict(chans=4, pools=2))
            spy = Spy(net)
            wb = run_recon(spy, csv, root, d, online_smaps="espirit", use_organ_mask=True)
        finally:
            osm.online_smaps = real
        assert spy.guides and all(g == (1, C, H, W) for g in spy.guides), spy.guides
        assert any("val/psnr" in c for c in wb.calls)


def test_gt_max_metrics_are_per_slice_and_scale_free():
    """metric_range "gt_max": PSNR against each slice's own peak, averaged over slices, so a
    global intensity scale (scale_fac) cannot move it; the fixed range-1 PSNR moves by
    -20 log10(scale)."""
    from training.metrics import compute_metrics
    g = torch.Generator().manual_seed(0)
    gt = torch.rand(3, 1, 32, 32, generator=g) * torch.tensor([0.2, 0.5, 1.0]).view(3, 1, 1, 1)
    pred = gt + 0.01 * torch.randn(gt.shape, generator=g)
    m = compute_metrics(gt, pred, data_range="gt_max")
    want = sum(float(10 * torch.log10(gt[b].max() ** 2 / (gt[b] - pred[b]).pow(2).mean()))
               for b in range(3)) / 3
    assert abs(float(m["psnr"]) - want) < 1e-3, (float(m["psnr"]), want)
    m3 = compute_metrics(3 * gt, 3 * pred, data_range="gt_max")
    for k in ("psnr", "ssim", "nrmse"):
        assert abs(float(m[k]) - float(m3[k])) < 1e-4, k
    f1, f3 = compute_metrics(gt, pred)["psnr"], compute_metrics(3 * gt, 3 * pred)["psnr"]
    assert abs(float(f1 - f3) - 20 * math.log10(3)) < 1e-3
    mask = torch.zeros(3, 1, 32, 32, dtype=torch.bool)
    mask[..., 4:28, 4:28] = True
    assert torch.isfinite(compute_metrics(gt, pred, data_range="gt_max", mask=mask)["psnr"])
    try:
        compute_metrics(gt, pred, data_range="volume_max")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown data_range accepted")


def _train_py_keys():
    """`_TRAIN_PY_KEYS` -- the training keys train.py consumes itself and filters out before the
    train_* call -- read from its source, since importing train.py pulls in wandb, the datasets
    and lpips."""
    import ast
    with open(os.path.join(REPO, "train.py"), encoding="utf-8") as f:
        tree = ast.parse(f.read())
    for node in ast.walk(tree):
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and getattr(node.targets[0], "id", None) == "_TRAIN_PY_KEYS"):
            return tuple(ast.literal_eval(node.value))
    raise AssertionError("train.py defines no _TRAIN_PY_KEYS")


TRAIN_PY_KEYS = _train_py_keys()


def test_generator_cells_and_config_keys():
    """The R8 sweep and the bridge-start cells: names, run dirs, and every config key reaches
    its training loop (configs generated fresh into a temp dir, read as train.py reads them)."""
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import make_guided_recon_configs as gen
    from models.guided_lpds import lggs_defaults
    from training.i2sb_recon import train_i2sb_recon
    assert gen.LGGS_PARAMS == lggs_defaults(attn_backend="triton", qk_init="torch")[0]
    assert gen.LGGS_PARAMS["sim_fun"] == "pidistance"
    names = [gen.cell_name(*c) for c in gen.cells()]
    assert names == ["lpdsnet_R8", "lggs_R8_g1", "tgvn_c6_R8_g1", "e2evarnet_R8"], names
    bridge = [f"sbtgvn_c8_{s}" for s in gen.BRIDGE_STARTS] + \
        [f"sblggs_{s}" for s in gen.BRIDGE_STARTS]
    assert [gen.cell_name(8, m, 1) for m in bridge] == [
        "sbtgvn_c8_guide_R8_g1", "sbtgvn_c8_adjoint_R8_g1", "sbtgvn_c8_acs_R8_g1",
        "sblggs_guide_R8_g1", "sblggs_adjoint_R8_g1", "sblggs_acs_R8_g1"]
    p = gen.MODELS["sblggs_adjoint"]["model"]["params"]
    assert {k: p[k] for k in gen.LGGS_PARAMS} == gen.LGGS_PARAMS     # the knee LGGS cell
    for n in gen.TGVN_CASCADE_SWEEP:
        p = gen.MODELS[f"tgvn_c{n}"]["model"]["params"]
        assert p["num_cascades"] == n and p["chans"] == 18 and p["sens_chans"] == 8
    try:
        import yaml
    except ImportError:
        print("    (skipped key check: no yaml here)")
        return
    loops = {"recon": (("training", "mri", "paths"), tr.train_recon),
             "i2sb_recon": (("training", "mri", "i2sb", "paths"), train_i2sb_recon)}
    with tempfile.TemporaryDirectory() as out:
        for models in (list(gen.DEFAULT_MODELS), bridge):
            subprocess.run([sys.executable, os.path.join(REPO, "scripts",
                                                         "make_guided_recon_configs.py"),
                            "--out", out, "--models", *models], check=True, cwd=REPO,
                           stdout=subprocess.DEVNULL)
        for name in names + [gen.cell_name(8, m, 1) for m in bridge]:
            with open(os.path.join(out, "knee", "guided", f"{name}.json")) as f:
                cfg = yaml.safe_load(f)             # how train.py reads it: 1e-06 is a STRING
            assert isinstance(cfg["scheduler"]["params"]["eta_min"], float), name
            blocks, fn = loops[cfg["task"]]
            params = inspect.signature(fn).parameters
            seen = set()
            for block in blocks:
                for k in cfg[block]:
                    if block == "training" and k in TRAIN_PY_KEYS:
                        continue                  # consumed by train.py itself, filtered out
                    assert k in params, f"{name}: {block}.{k} is not a {fn.__name__} argument"
                    assert k not in seen, f"{name}: {k} in two blocks"
                    seen.add(k)
            d = cfg["data"]["train"]
            assert d["name"] == "fastmri_paired"
            assert set(inspect.signature(get_paired_knee_loader).parameters) >= set(d) - {"name"}
            if gen.NORMALIZATION == "volume":
                assert "scale_fac" not in d and d["volume_scales"] == gen.VOLUME_SCALES
                assert (d["volume_stat"], d["side_volume_stat"]) == ("acs_p95", "full_p95")
            else:
                assert (d["scale_fac"], d["side_scale_fac"]) == (gen.PDFS_SCALE_FAC,
                                                                 gen.PD_SCALE_FAC)
            assert cfg["paths"]["save_dir"] == f"trained_nets/guided_recon/knee/{gen.run_tag()}/{name}"
            guided = gen.MODELS[name.split("_R")[0]]["guided"]
            assert ("from_PD" in cfg["experiment"]["name"]) == guided, cfg["experiment"]["name"]
            if cfg["task"] == "i2sb_recon":
                for k in ("kind", "tau", "n_points", "beta_max"):
                    assert cfg["model"]["params"][k] == cfg["i2sb"][k], (name, k)
                assert cfg["i2sb"]["x1_source"] == gen.MODELS[name.split("_R")[0]]["x1_source"]
                assert cfg["i2sb"]["tau_scale"] == gen.TAU_SCALE, name
                assert (gen.TAU_SCALE == "none") == (gen.NORMALIZATION == "volume")
                assert isinstance(cfg["i2sb"]["dc_lam"], float), (name, cfg["i2sb"]["dc_lam"])
                assert cfg["i2sb"]["dc_iters"] > 0, name
            assert cfg["mri"]["guide_R"] == 1
            assert cfg["training"]["metric_range"] == 1.0, name       # fixed peak (2026-11-24)


def test_noise_presets():
    """--noise: the training range and val sigma per preset, and a run tag of its own (also for
    the bridge tau calibration file) for every preset but the grid's."""
    import yaml
    want = {"grid": ([0.01, 0.02], 0.0, "s4"), "low": ([0.0, 0.01], 0.0, "s4_noise-low"),
            "vlow": ([0.0, 0.001], 0.0, "s4_noise-vlow"), "none": ([0.0, 0.0], 0.0, "s4_noise-none")}
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import make_guided_recon_configs as gen
    assert gen.NOISE == "vlow"                    # the default every launcher inherits
    with tempfile.TemporaryDirectory() as out:
        for preset, (rng, val, tag) in want.items():
            d = os.path.join(out, preset)
            subprocess.run([sys.executable, os.path.join(REPO, "scripts",
                                                         "make_guided_recon_configs.py"),
                            "--models", "tgvn_c8", "sbtgvn_c8_guide", "--noise", preset,
                            "--out", d], check=True, cwd=REPO, stdout=subprocess.DEVNULL)
            cfg = yaml.safe_load(open(os.path.join(d, "knee", "guided", "tgvn_c8_R8_g1.json")))
            t = cfg["training"]
            assert t["noise_std"] == rng and t["val_noise_std"] == val, (preset, t["noise_std"])
            # adjust_accel OFF on every run (2026-11-17): absent or false, never true
            assert not cfg["mri"].get("adjust_accel", False), cfg["mri"].get("adjust_accel")
            assert cfg["paths"]["save_dir"] == f"trained_nets/guided_recon/knee/{tag}/tgvn_c8_R8_g1"
            cells = subprocess.run(
                [sys.executable, os.path.join(REPO, "scripts", "make_guided_recon_configs.py"),
                 "--models", "sbtgvn_c8_guide", "--noise", preset, "--list-cells"],
                check=True, cwd=REPO, capture_output=True, text=True).stdout.splitlines()
            tau_file = cells[0].split(chr(9))[5]
            assert tau_file.endswith("guide_R8_volume_s4.json" if preset == "grid"
                                     else f"guide_R8_volume_s4_noise-{preset}.json"), tau_file


def test_zero_added_noise_trains():
    """noise preset "none": sigma_n = 0 everywhere -- the noise-conditioned nets take it."""
    from training.i2sb_recon import train_i2sb_recon
    import physics.online_smaps as osm
    with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as d:
        csv, _ = make_data(root)
        loader = lambda: get_paired_knee_loader(csv, [root], batch_size=1, shuffle=False,  # noqa: E731
                                                drop_last=False, scale_fac=1.0, start_slice=1,
                                                end_slice=3, num_workers=0, pad_multiple=2)
        real = osm.online_smaps
        osm.online_smaps = lambda y, mask, **kw: torch.from_numpy(MAPS)[None].expand_as(y)
        try:
            for net in (_tiny_bridge_lggs(), BridgeSpy(
                    __import__("models.tgvn", fromlist=["BridgeTGVN"]).BridgeTGVN(
                        tau=0.1, **TINY_TGVN))):
                train_i2sb_recon(net, torch.optim.Adam(net.parameters(), lr=1e-4), None, "cpu",
                                 loader(), loader(), num_epochs=1, steps_per_epoch=1,
                                 val_every_epochs=1, R=4, acs_lines=4,
                                 kspace_type="measurement_awgn", online_smaps="espirit",
                                 noise_std=(0.0, 0.0), val_noise_std=0.0, val_seed=0,
                                 loss_type="complex-mse", tau=0.1, val_mode="full_recon",
                                 val_nfe=2, guide_R=1, save_dir=d)
                assert all(torch.isfinite(p).all() for p in net.parameters())
        finally:
            osm.online_smaps = real


def test_sbunet_baselines_train():
    """The plain UNet bridge baselines (make_guided_recon_configs.py: sbunet, sbunet_guided)
    train on the paired loader: the unguided one is handed no guide, the guided one gets the
    coil-combined side image at every call, as two extra input channels."""
    from training.i2sb_recon import train_i2sb_recon
    from models.sb_recon_unet import SBReconUnet
    import physics.online_smaps as osm
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import make_guided_recon_configs as gen
    for name, guided in (("sbunet", False), ("sbunet_guided", True)):
        spec = gen.MODELS[name]
        assert spec["guided"] == guided and spec["x1_source"] == "adjoint"
        assert spec["model"]["type"] == "SBReconUnet"
        assert spec["model"]["params"]["guided"] == guided
    with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as d:
        csv, _ = make_data(root)
        loader = lambda: get_paired_knee_loader(csv, [root], batch_size=1, shuffle=False,  # noqa: E731
                                                drop_last=False, scale_fac=1.0, start_slice=1,
                                                end_slice=3, num_workers=0, pad_multiple=2)
        real = osm.online_smaps
        osm.online_smaps = lambda y, mask, **kw: torch.from_numpy(MAPS)[None].expand_as(y)
        try:
            for guided in (False, True):
                net = SBReconUnet(guided=guided, model_channels=8, num_res_blocks=1,
                                  channel_mult=[1, 2], attention_resolutions=[], image_size=32,
                                  num_heads=1, num_head_channels=-1, kind="brownian", tau=0.1,
                                  n_points=1000, beta_max=0.3)
                seen = []
                fwd = net.forward
                net.forward = lambda *a, guide=None, **k: (seen.append(guide), fwd(*a, guide=guide, **k))[1]
                train_i2sb_recon(net, torch.optim.Adam(net.parameters(), lr=1e-4), None, "cpu",
                                 loader(), loader(), num_epochs=1, steps_per_epoch=1,
                                 val_every_epochs=1, R=4, acs_lines=4,
                                 kspace_type="measurement_awgn", online_smaps="espirit",
                                 noise_std=(0.0, 0.01), val_noise_std=0.0, val_seed=0,
                                 loss_type="complex-mse", tau=0.1, val_mode="full_recon",
                                 val_nfe=2, guide_R=1, dc_iters=7, save_dir=d)
                assert seen, "the net was never called"
                if guided:
                    assert all(g is not None and torch.is_complex(g) for g in seen)
                else:
                    assert all(g is None for g in seen)
                assert all(torch.isfinite(p).all() for p in net.parameters())
        finally:
            osm.online_smaps = real


def test_sbunet_inv_is_the_i2sb_inversion_bridge():
    """sbunet_inv (I2SB-Inversion as its code runs it): the bridge starts at the guide image
    combined with the guide's OWN maps (online ESPIRiT on the fully-sampled side scan), the UNet
    sees only x_t and the step -- no x1 channels, no guide channels, no guide handed in -- and
    predicts eps, trained by the eps-matching loss; their optimizer and schedule."""
    from training.i2sb_recon import train_i2sb_recon
    import training.i2sb_recon as tir
    from models.sb_recon_unet import SBReconUnet
    import physics.online_smaps as osm
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import make_guided_recon_configs as gen
    spec = gen.MODELS["sbunet_inv"]
    assert spec["guided"] and spec["x1_source"] == "guide"         # paired data: x1 needs it
    p = spec["model"]["params"]
    assert spec["model"]["type"] == "SBReconUnet" and not p["cond_x1"] and not p["guided"]
    assert p["predict"] == "eps" and p["model_channels"] == 256
    assert p["channel_mult"] == [1, 1, 2, 2, 4, 4] and p["attention_resolutions"] == [40, 20, 10]
    assert p["num_head_channels"] == 64 and p["resblock_updown"] and p["use_scale_shift_norm"]
    assert spec["i2sb"]["guide_maps"] == "own" and "val_nfe" not in spec["i2sb"]
    assert spec["i2sb"]["support_thresh"] is None
    # the shared training protocol AND objective (complex-MSE on x0): nothing of its own
    assert not spec.get("training") and "optimizer" not in spec and "scheduler" not in spec
    with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as d:
        csv, _ = make_data(root)
        loader = lambda: get_paired_knee_loader(csv, [root], batch_size=1, shuffle=False,  # noqa: E731
                                                drop_last=False, scale_fac=1.0, start_slice=1,
                                                end_slice=3, num_workers=0, pad_multiple=2)
        real, real_start = osm.online_smaps, tir.bridge_start
        full_mask_calls = []

        def fake_maps(y, mask, **kw):
            full_mask_calls.append(bool(torch.as_tensor(mask).bool().all()))
            return torch.from_numpy(MAPS)[None].expand_as(y)
        osm.online_smaps = fake_maps
        starts, seen = [], []

        def spy_start(y, E, source="adjoint", guide_image=None, **kw):
            starts.append((source, guide_image is not None))
            return real_start(y, E, source, guide_image=guide_image, **kw)
        tir.bridge_start = spy_start
        try:
            net = SBReconUnet(cond_x1=False, guided=False, predict="eps", model_channels=8,
                              num_res_blocks=1, channel_mult=[1, 2], attention_resolutions=[],
                              image_size=32, num_heads=1, num_head_channels=-1, kind="brownian",
                              tau=0.1, n_points=1000, beta_max=0.3)
            assert not net.cond_x1 and not net.guided and net.predict == "eps"
            fwd = net.forward
            net.forward = lambda *a, guide=None, **k: (seen.append(guide), fwd(*a, guide=guide, **k))[1]
            train_i2sb_recon(net, torch.optim.Adam(net.parameters(), lr=1e-4), None, "cpu",
                             loader(), loader(), num_epochs=1, steps_per_epoch=1,
                             val_every_epochs=1, R=4, acs_lines=4,
                             kspace_type="measurement_awgn", online_smaps="espirit",
                             noise_std=(0.0, 0.01), val_noise_std=0.0, val_seed=0,
                             loss_type="complex-mse", tau=0.1, val_mode="full_recon",
                             val_nfe=2, guide_R=1, dc_iters=7, x1_source="guide",
                             guide_maps="own", loss_target="eps", save_dir=d)
        finally:
            osm.online_smaps, tir.bridge_start = real, real_start
        assert starts and all(s == ("guide", True) for s in starts), starts
        assert seen and all(g is None for g in seen)
        assert all(torch.isfinite(p).all() for p in net.parameters())
        # once per measurement on the undersampled target, once on the fully-sampled guide
        assert True in full_mask_calls and False in full_mask_calls, full_mask_calls


def test_contrast_transfer_nets_are_tiny_and_start_at_the_identity():
    from models.contrast_transfer import ContrastTransfer
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import make_guided_recon_configs as gen
    g = torch.randn(2, 1, H, W, dtype=torch.complex64)
    for name, p in gen.TRANSFER_NETS.items():
        net = ContrastTransfer(**p)
        n = sum(q.numel() for q in net.parameters())
        assert n < 30_000, (name, n)
        out = net(g)
        assert out.shape == g.shape and out.is_complex()
        assert torch.allclose(out, g, atol=1e-6), name                 # identity at init
        g5 = g[:, None]                                                 # (B, G, 1, H, W)
        assert net(g5).shape == g5.shape
    raises(ValueError, lambda: ContrastTransfer(arch="mlp"), "arch")
    raises(TypeError, lambda: ContrastTransfer()(g.abs()), "complex")


def test_contrast_transfer_pretrains_on_the_recon_guide():
    """The pretraining loop sees the guide exactly as LGGS does (the paired loader's side scan,
    coil-combined under the operator's maps) and the PDFS target; it learns, validates against the
    raw guide's floor, and checkpoints at validation."""
    from models.contrast_transfer import ContrastTransfer
    from training.contrast_transfer import train_contrast_transfer
    import physics.online_smaps as osm
    with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as d:
        csv, _ = make_data(root)
        loader = lambda: get_paired_knee_loader(csv, [root], batch_size=1, shuffle=False,  # noqa: E731
                                                drop_last=False, scale_fac=1.0, start_slice=1,
                                                end_slice=3, num_workers=0, pad_multiple=1)
        real = osm.online_smaps
        osm.online_smaps = lambda y, mask, **kw: torch.from_numpy(MAPS)[None].expand_as(y)
        wb = FakeWandb() if "FakeWandb" in globals() else None
        seen = []
        try:
            torch.manual_seed(0)
            net = ContrastTransfer(arch="unet", width=4, levels=2)
            fwd = net.forward
            net.forward = lambda g: (seen.append(tuple(g.shape)), fwd(g))[1]
            before = [q.detach().clone() for q in net.parameters()]
            train_contrast_transfer(net, torch.optim.Adam(net.parameters(), lr=1e-2), None, "cpu",
                                    loader(), loader(), wandb=wb, num_epochs=2,
                                    steps_per_epoch=3, val_every_epochs=1, batch_size=2,
                                    crop=(16, 12), R=4, acs_lines=4,
                                    online_smaps="espirit", noise_std=(0.0, 0.01),
                                    val_noise_std=0.0, save_dir=d)
        finally:
            osm.online_smaps = real
        # loader serves one slice; training stacks batch_size centre crops, validation one
        assert (2, 1, 16, 12) in seen and (1, 1, 16, 12) in seen, set(seen)
        assert set(seen) <= {(2, 1, 16, 12), (1, 1, 16, 12)}, set(seen)
        from training.contrast_transfer import _center_crop
        a = torch.arange(6 * 7.0).view(1, 1, 6, 7)
        assert torch.equal(_center_crop(a, (2, 3)), a[..., 2:4, 2:5])
        raises(ValueError, lambda: _center_crop(a, (8, 3)), "larger")
        assert any(not torch.equal(a, b) for a, b in zip(before, net.parameters()))
        assert sorted(f for f in os.listdir(d) if f.endswith(".ckpt")) == \
            ["net.ckpt", "net_bestval.ckpt"]
        if wb is not None:
            keys = {k for c in wb.calls for k in c}
            assert {"train/loss", "val/psnr", "val/ssim", "val/guide_psnr"} <= keys, keys


def test_lggs_separate_guide_transforms():
    """separate_guide_w / separate_guide_conv: the guide gets its own W_phi, W_alpha (tied across
    layers) or its own analysis conv per layer; each starts as a copy, so the untrained net is
    plain LGGS exactly; the copies then carry the guide alone, take gradients, are projected, and
    the defaults add nothing to the state dict."""
    from models.guided_lpds import LGGSNet
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import make_guided_recon_configs as gen
    assert gen.MODELS["lggs_guide_w"]["model"]["params"] == dict(gen.LGGS_PARAMS,
                                                                  separate_guide_w=True)
    assert gen.MODELS["lggs_guide_conv"]["model"]["params"] == dict(gen.LGGS_PARAMS,
                                                                     separate_guide_conv=True)
    kw = dict(K=3, M=8, P=3, s=2, Mh=4, guide_window=3, attn_backend="gather")
    maps = torch.from_numpy(MAPS)[None]
    E = Mask(torch.ones(1, 1, H, W)) @ FFT2D() @ Sense(maps)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 1, H, W, generator=g, dtype=torch.complex64)
    guide = torch.randn(1, 1, H, W, generator=g, dtype=torch.complex64)
    y = E(x)

    def build(**extra):
        torch.manual_seed(0)
        return LGGSNet(**kw, **extra)

    def out(net):
        return net(y, guide=guide, E=E, sigma=torch.tensor(0.05))[0]

    base = build()
    assert not any("_g." in k or "guide_analysis" in k for k in base.state_dict())
    ref = out(base).detach()
    for flag in ("separate_guide_w", "separate_guide_conv"):
        net = build(**{flag: True})
        assert torch.allclose(out(net), ref, atol=1e-5), flag      # identical at init
        if flag == "separate_guide_w":
            pr = [layer.prox.prox for layer in net.layers]
            assert all(p.Wphi_g is pr[0].Wphi_g and p.Walpha_g is pr[0].Walpha_g for p in pr)
            assert pr[0].Wphi_g is not pr[0].Wphi and pr[0].Walpha_g is not pr[0].Walpha
            own = list(pr[0].Wphi_g.parameters()) + list(pr[0].Walpha_g.parameters())
        else:
            ga = [layer.guide_analysis for layer in net.layers]
            assert all(a is not None and a is not layer.analysis
                       for a, layer in zip(ga, net.layers))
            assert ga[0] is not ga[1]                                   # per layer
            # the LAST layer's dual update feeds nothing (the net returns x), so neither its A nor
            # its A_g gets a gradient -- as in plain LGGS; every other layer's A_g does
            own = [p for a in ga[:-1] for p in a.parameters()]
        out(net).abs().pow(2).sum().backward()
        assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in own), flag
        if flag == "separate_guide_conv":
            last = net.layers[-1]
            assert all(p.grad is None or p.grad.abs().sum() == 0
                       for p in list(last.analysis.parameters())
                       + list(last.guide_analysis.parameters()))
        with torch.no_grad():                                           # they act on the guide
            for p in own:
                p.mul_(1.5)
        assert not torch.allclose(out(net), ref, atol=1e-4), flag
        net2 = build(**{flag: True})
        net2.load_state_dict(net.state_dict())                          # tied copies reload
        assert torch.allclose(out(net2), out(net), atol=1e-6)
        if flag == "separate_guide_conv":
            with torch.no_grad():
                net.layers[0].guide_analysis.weight = net.layers[0].guide_analysis.weight * 100
            net.project()
            w = net.layers[0].guide_analysis.weight
            assert float(w.abs().pow(2).sum(dim=(2, 3)).sqrt().max()) <= 1 + 1e-5


def test_lggs_with_a_frozen_guide_transfer():
    """lggs_<ct>: LGGS loads the pretrained transfer frozen, applies it to every guide before its
    own mean subtraction, keeps it in eval mode, and carries its weights in its state dict."""
    from models.contrast_transfer import ContrastTransfer
    from models.guided_lpds import LGGSNet
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import make_guided_recon_configs as gen
    spec = gen.MODELS["lggs_ct_unet8"]
    assert spec["transfer"] == "ct_unet8" and spec["model"]["type"] == "LGGS"
    p = dict(arch="patch", width=4, depth=2, kernel=3)
    with tempfile.TemporaryDirectory() as d:
        torch.manual_seed(0)
        ct = ContrastTransfer(**p)
        with torch.no_grad():
            for q in ct.parameters():
                q.normal_(0, 0.3)                                      # not the identity
        ck = os.path.join(d, "net_bestval.ckpt")
        torch.save({"model_state_dict": ct.state_dict()}, ck)
        kw = dict(K=2, M=8, P=3, s=2, Mh=4, guide_window=3, attn_backend="gather")
        net = LGGSNet(**kw, guide_transfer={"params": p, "ckpt": ck})
        assert all(not q.requires_grad for q in net.guide_transfer.parameters())
        assert any(q.requires_grad for q in net.parameters())
        net.train()
        assert net.training and not net.guide_transfer.training
        g = torch.randn(1, 1, H, W, dtype=torch.complex64)
        ref = torch.zeros(1, 1, H, W, dtype=torch.complex64)
        (w,) = net._prep_guides(g, ref)
        t = ct(g).detach()
        assert torch.allclose(w, t - t.mean(dim=(-3, -2, -1), keepdim=True), atol=1e-5)
        sd = net.state_dict()
        assert any(k.startswith("guide_transfer.") for k in sd)
        net2 = LGGSNet(**kw, guide_transfer={"params": p, "ckpt": ck})
        net2.load_state_dict(sd)
    with tempfile.TemporaryDirectory() as out:
        r = subprocess.run([sys.executable, os.path.join(REPO, "scripts",
                                                         "make_guided_recon_configs.py"),
                            "--models", "lggs_ct_unet8", "ct_unet8", "--out", out],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        cfg = json.load(open(os.path.join(out, "knee", "guided", "lggs_ct_unet8_R8_g1.json")))
        tcfg = json.load(open(os.path.join(out, "knee", "guided", "ct_unet8_R8_g1.json")))
        gt = cfg["model"]["params"]["guide_transfer"]
        assert gt["params"] == tcfg["model"]["params"]
        assert gt["ckpt"] == tcfg["paths"]["save_dir"] + "/net_bestval.ckpt"
        assert tcfg["task"] == "contrast_transfer" and set(tcfg["training"]) >= {
            "num_epochs", "steps_per_epoch", "loss_type", "loss_on", "noise_std"}


def test_one_tau_for_every_start():
    """--tau: the same tau in every bridge cell (model and i2sb), no calibration file, and the
    cell names tagged so the runs never share a dir with calibrated ones."""
    import yaml
    with tempfile.TemporaryDirectory() as out:
        cells = subprocess.run(
            [sys.executable, os.path.join(REPO, "scripts", "make_guided_recon_configs.py"),
             "--models", "sbtgvn_c8_guide", "sbtgvn_c8_acs", "sbtgvn_c8_adjoint", "--tau",
             "0.07", "--list-cells"], check=True, cwd=REPO, capture_output=True, text=True
        ).stdout.splitlines()
        rows = [c.split(chr(9)) for c in cells if c.strip()]          # tab-separated
        assert [r[4] for r in rows] == [f"sbtgvn_c8_{s}_R8_g1_tau0.07"
                                        for s in ("guide", "acs", "adjoint")]
        assert all(r[5] == "-" for r in rows)
        subprocess.run([sys.executable, os.path.join(REPO, "scripts",
                                                     "make_guided_recon_configs.py"),
                        "--models", "sbtgvn_c8_guide", "sbtgvn_c8_acs", "--tau", "0.07",
                        "--out", out], check=True, cwd=REPO, stdout=subprocess.DEVNULL)
        for s_ in ("guide", "acs"):
            name = f"sbtgvn_c8_{s_}_R8_g1_tau0.07"
            cfg = yaml.safe_load(open(os.path.join(out, "knee", "guided", f"{name}.json")))
            assert cfg["i2sb"]["tau"] == cfg["model"]["params"]["tau"] == 0.07
            assert cfg["i2sb"]["x1_source"] == s_
            assert cfg["paths"]["save_dir"].endswith(name)


def test_bridge_tau_is_read_per_start_and_normalization():
    """Volume norm: tau = TAU_MARGIN_ABS x the absolute gap rule, no tau_ref. Fixed norm:
    TAU_MARGIN x the relative gap rule, tau_ref calibrated. Files keyed by start, R and
    normalization, run set and noise preset; no file -> the zero-filled fallback, flagged
    uncalibrated."""
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import make_guided_recon_configs as gen
    with tempfile.TemporaryDirectory() as root:
        assert gen.bridge_tau("guide", 8, root=root, normalization="volume") == \
            (gen.TAU, None, False)
        assert gen.bridge_tau("guide", 8, root=root, normalization="fixed") == \
            (gen.TAU, gen.TAU_REF, False)
        os.makedirs(os.path.join(root, gen.BRIDGE_TAU_DIR))
        cal = {"tau_abs": 0.1, "tau_rel": 0.2, "tau_ref": 0.9}
        for norm in ("volume", "fixed"):
            with open(os.path.join(root, gen.BRIDGE_TAU_DIR, f"guide_R8_{norm}_{gen.RUN_TAG}{gen._noise_suffix()}.json"), "w") as f:
                json.dump(cal, f)
        tau, tau_ref, ok = gen.bridge_tau("guide", 8, root=root, normalization="volume")
        assert ok and abs(tau - gen.TAU_MARGIN_ABS * 0.1) < 1e-3 and tau_ref is None
        tau, tau_ref, ok = gen.bridge_tau("guide", 8, root=root, normalization="fixed")
        assert ok and abs(tau - gen.TAU_MARGIN * 0.2) < 1e-3 and tau_ref == 0.9
        assert gen.bridge_tau("acs", 8, root=root, normalization="volume")[2] is False
    assert gen.bridge_tau_path(8, "sbtgvn_c8_acs") == \
        f"{gen.BRIDGE_TAU_DIR}/acs_R8_{gen.NORMALIZATION}_{gen.RUN_TAG}{gen._noise_suffix()}.json"
    assert gen.bridge_tau_path(8, "tgvn_c8") is None


def test_volume_stats_and_per_volume_loader_scaling():
    """scripts/volume_scale_stats.py writes per-volume foreground percentiles (full and
    ACS-only); the loader divides each volume -- main and guide separately -- by its own."""
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import volume_scale_stats as vss
    with tempfile.TemporaryDirectory() as root:
        csv, _ = make_data(root)
        out = os.path.join(root, "vs.json")
        argv = sys.argv
        sys.argv = ["volume_scale_stats.py", "--splits", csv, "--kspace-roots", root,
                    "--stride", "1", "--center-frac", "0.25", "--out", out]
        try:
            vss.main()
        finally:
            sys.argv = argv
        vols = json.load(open(out))["volumes"]
        assert {"pdfs0.h5", "pd0.h5"} <= set(vols)
        v = vols["pdfs0.h5"]
        assert v["contrast"] == "pdfs" and v["acs_p95"] > 0 and v["full_p95"] > 0
        assert v["full_p90"] <= v["full_p95"] <= v["full_p99"]
        kw = dict(start_slice=1, end_slice=3, enumerate_slices=True)
        base = PairedKneeDataset(csv, root, scale_fac=1.0, **kw)
        vol = PairedKneeDataset(csv, root, volume_scales=out, volume_target=2.0, **kw)
        for idx in (0, 3):
            b, w = base[idx], vol[idx]
            i = base.index[idx][0]
            pd_path, fs_path = base.pairs[i][:2]
            main = 2.0 / vols[os.path.basename(fs_path)]["acs_p95"]
            side = 2.0 / vols[os.path.basename(pd_path)]["full_p95"]
            assert torch.allclose(w[0], main * b[0], rtol=1e-4, atol=1e-6)
            assert torch.allclose(w[5], side * b[5], rtol=1e-4, atol=1e-6)
        del vols["pd0.h5"]
        json.dump({"volumes": vols}, open(out, "w"))
        raises(KeyError, lambda: PairedKneeDataset(csv, root, volume_scales=out), "pd0.h5")


def test_guide_display_uses_the_operators_maps():
    """A k-space guide (TGVN's) is shown as |S^H F^-1 k| with the operator's maps -- what an
    image guide and the i2sb guide start are -- not as its coil RSS; RSS only without maps."""
    from scripts.eval_guided_recon import guide_image
    k = torch.randn(1, C, H, W, dtype=torch.complex64)
    maps = torch.from_numpy(MAPS)[None]
    want = Sense(maps).adjoint(ifftc(k)).abs()

    class KNet:
        guide_domain = "kspace"
    (lab, seen), = tr.guide_display(KNet(), k, k, 1, smaps=maps)
    assert lab == "guide" and torch.allclose(seen, want, atol=1e-6)
    tiles = tr.guide_display(KNet(), k, k, 2, smaps=maps)          # the reference tile too
    assert torch.allclose(tiles[1][1], want, atol=1e-6)
    (_, rss), = tr.guide_display(KNet(), k, k, 1)                   # no maps: RSS fallback
    assert torch.allclose(rss, ifftc(k).abs().pow(2).sum(1, keepdim=True).sqrt(), atol=1e-6)
    E = Mask(torch.ones(1, 1, H, W)) @ FFT2D() @ Sense(maps)
    assert torch.allclose(guide_image({"guide": k, "E": E}), want, atol=1e-6)
    assert torch.allclose(guide_image({"guide": k, "smaps": maps}), want, atol=1e-6)
    img = torch.randn(1, 1, H, W, dtype=torch.complex64)
    assert torch.allclose(guide_image({"guide": img}), img.abs())


def test_guide_undersampling():
    side = torch.randn(1, C, H, W, dtype=torch.complex64) + 1
    assert tr.undersample_guide(side, 1) is side
    g = tr.undersample_guide(side, 2, guide_offset=0)
    cols = (g[0, 0] != 0).any(dim=0)
    assert cols.tolist() == [i % 2 == 0 for i in range(W)]            # every 2nd line, no ACS
    phases = {tuple((tr.undersample_guide(side, 2, guide_offset="random")[0, 0] != 0)
                    .any(dim=0).tolist()) for _ in range(20)}
    assert len(phases) == 2                                          # redrawn per call
    sm = torch.randn(1, C, H, W, dtype=torch.complex64)
    from operators.truncate import Truncate
    k = tr._guide(TGVN(**TINY_TGVN), side, sm, Truncate((H, W), (H, W)), "cpu", 2, 0,
                  "uniform", 0)
    assert torch.equal(k, g)


def test_cond_plane_backward():
    """Backward through a noise-conditioned plane, with the scale DEPENDING on the input (as it
    does through a real Cholesky). An in-place rescale of the plane failed exactly here on the
    cluster: "modified by an inplace operation ... AsStridedBackward0"."""
    from models.tgvn import CondNormUnet
    torch.manual_seed(0)
    u = CondNormUnet(4, 2, n_cond=2, noise_channels=(1,))
    x = torch.randn(1, 1, H, W, 2, requires_grad=True)
    u.cond = torch.tensor([[0.3, 0.05]])
    u(x).pow(2).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert all(p.grad is not None for p in u.parameters() if p.requires_grad)


def test_cond_plane_is_scale_equivariant():
    from models.tgvn import CondNormUnet
    torch.manual_seed(0)
    u = CondNormUnet(4, 2, n_cond=2, noise_channels=(1,)).eval()
    x = torch.randn(2, 1, H, W, 2)
    cond = torch.tensor([[0.3, 0.05], [-0.2, 0.02]])
    with torch.no_grad():
        u.cond = cond
        out = u(x)
        u.cond = cond * torch.tensor([1.0, 7.0])                      # sigma x 7, position kept
        out7 = u(7.0 * x)
        u.cond = cond * torch.tensor([1.0, 3.0])                      # sigma moves: output moves
        out3 = u(x)
    assert torch.allclose(out7, 7.0 * out, rtol=1e-3, atol=1e-4)
    assert not torch.allclose(out3, out, atol=1e-5)
    u.cond = None
    raises(RuntimeError, lambda: u(x), "cond")


def _tiny_batch():
    with tempfile.TemporaryDirectory() as root:
        csv, _ = make_data(root)
        k, _, _, _, _, side = PairedKneeDataset(csv, root, scale_fac=1.0)[0]
    k, side = k[None], side[None]
    mask = get_mask_cached(k[:, :1], R=4, acs_lines=4, mode="uniform")
    return mask * k, side, Mask(mask) @ FFT2D() @ Sense(torch.from_numpy(MAPS)[None])


def test_tgvn_cond_and_known_maps():
    y, side, E = _tiny_batch()
    net = TGVN(cond_sigma=True, **TINY_TGVN)
    raises(ValueError, lambda: net(y, E=E, guide=side), "sigma")
    assert net(y, E=E, sigma=torch.tensor([0.01]), guide=side)[0].shape == (1, 1, H, W)
    km = TGVN(use_smaps=True, output="complex", **TINY_TGVN)
    assert km.net.sens_net is None and km.uses_operator_smaps
    out = km(y, E=E, guide=side)[0]
    assert out.is_complex() and out.shape == (1, 1, H, W)
    raises(ValueError, lambda: TGVN(output="complex", **TINY_TGVN), "use_smaps")


def test_bridge_tgvn_forward():
    from models.tgvn import BridgeTGVN
    from sb.base import build_schedule
    y, side, E = _tiny_batch()
    net = BridgeTGVN(tau=0.1, **TINY_TGVN)
    net.assert_schedule_matches(build_schedule(kind="brownian", tau=0.1, n_points=1000))
    x_t = E.adjoint(y)
    out, _ = net(x_t, sigma=build_schedule(tau=0.1).std_fwd[[500]], y=y, E=E,
                 sigma_n=torch.tensor([0.01]), guide=side)
    assert out.is_complex() and out.shape == (1, 1, H, W)
    raises(ValueError, lambda: net(x_t, sigma=None, y=y, E=E, sigma_n=0.01, guide=side),
           "bridge position")


class BridgeSpy(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net, self.guides = net, []
        for a in ("guided", "guide_domain", "uses_operator_smaps", "pad_stride"):
            setattr(self, a, getattr(net, a))

    def assert_schedule_matches(self, sched):
        self.net.assert_schedule_matches(sched)

    def forward(self, x_t, sigma=None, x1=None, y=None, E=None, sigma_n=None, guide=None):
        self.guides.append(guide.detach().clone())
        return self.net(x_t, sigma=sigma, x1=x1, y=y, E=E, sigma_n=sigma_n, guide=guide)


def test_val_panel_shows_the_guides():
    """val/recon_example = zf | recon | gt | residual, + the guide as seen, + the fully-sampled
    guide when it was accelerated; nothing extra for an unguided net."""
    with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as d:
        csv, _ = make_data(root)
        for net, extra, tiles in ((TGVN(**TINY_TGVN), {}, 5),
                                  (TGVN(**TINY_TGVN), {"guide_R": 2}, 6),
                                  (TGVN(guided=False, **TINY_TGVN), {}, 4)):
            wb = run_recon(net, csv, root, d, **extra)
            n, cap = panel_tiles(wb.last("val/recon_example"))
            assert n == tiles, (extra, n, tiles)
            assert ("guide" in cap) == (tiles > 4), cap
    seen = torch.randn(1, C, H, W, dtype=torch.complex64)
    tl = tr.guide_display(TGVN(**TINY_TGVN), seen, seen, 1)
    assert [l for l, _ in tl] == ["guide"] and tl[0][1].shape == (1, 1, H, W)
    assert torch.allclose(tl[0][1], ifftc(seen).abs().pow(2).sum(1, keepdim=True).sqrt())
    assert tr.guide_display(TGVN(**TINY_TGVN), None, seen, 1) == []


def test_intensity_relative_bridge_noise():
    """kappa scales the injected noise and nothing else, forward and reverse; the slice scale is
    scale-equivariant; a relative bridge without tau_ref is refused."""
    from sb.base import build_schedule, bridge_coeffs, forward_sample, reverse_sample
    from sb.i2sb_recon import bridge_noise_scale, slice_scale
    sched = build_schedule(kind="brownian", tau=0.03, n_points=1000)
    x0 = torch.randn(2, 1, 64, 64, dtype=torch.complex64)
    step = torch.full((2,), 500, dtype=torch.long)
    kappa = torch.tensor([0.5, 3.0])
    torch.manual_seed(0)
    xt = forward_sample(sched, step, x0, x0, noise_scale=kappa)
    std = float(bridge_coeffs(sched)[2][500])
    emp = (xt - x0).abs().pow(2).flatten(1).mean(1).sqrt()
    assert torch.allclose(emp, kappa * std, rtol=0.03), (emp, kappa * std)
    det = forward_sample(sched, step, x0, 2 * x0, deterministic=True, noise_scale=kappa)
    assert torch.allclose(det, forward_sample(sched, step, x0, 2 * x0, deterministic=True))
    # reverse: with a regressor that ignores x_t the state is linear in the injected noise, so
    # (noisy - noise-free) scales by exactly kappa under the same seed
    oracle = lambda x_t, n: x0                                              # noqa: E731
    run = lambda **kw: reverse_sample(sched, oracle, 2 * x0, nfe=8, verbose=False, **kw)[0]
    det = run(deterministic=True)
    assert torch.allclose(det, run(deterministic=True, noise_scale=kappa))
    torch.manual_seed(1)
    noisy1 = run()
    torch.manual_seed(1)
    noisyk = run(noise_scale=kappa)
    assert torch.allclose(noisyk - det, kappa.view(2, 1, 1, 1) * (noisy1 - det), atol=1e-5)
    # slice scale
    img = torch.zeros(2, 1, H, W, dtype=torch.complex64)
    img[:, :, 8:24, 8:24] = 1.0 + 0.1 * torch.randn(2, 1, 16, 16)
    s = slice_scale(img)
    assert torch.allclose(slice_scale(3.0 * img), 3.0 * s, rtol=1e-4)
    assert abs(float(s[0]) - 1.0) < 0.05                      # the foreground's RMS, not the frame's
    assert bridge_noise_scale(img) is None
    assert torch.allclose(bridge_noise_scale(img, "x1_rms", 2.0), s / 2.0)
    raises(ValueError, lambda: bridge_noise_scale(img, "x1_rms", None), "tau_ref")


def test_i2sb_recon_end_to_end_bridge_tgvn_with_2x_guide():
    from models.tgvn import BridgeTGVN
    from training.i2sb_recon import train_i2sb_recon
    import physics.online_smaps as osm
    with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as d:
        csv, _ = make_data(root)
        loader = lambda: get_paired_knee_loader(csv, [root], batch_size=1, shuffle=False,
                                                drop_last=False, scale_fac=1.0, start_slice=1,
                                                end_slice=3, num_workers=0)
        spy = BridgeSpy(BridgeTGVN(tau=0.1, **TINY_TGVN))
        wb = FakeWandb()
        real = osm.online_smaps
        osm.online_smaps = lambda y, mask, **kw: torch.from_numpy(MAPS)[None].expand_as(y)
        try:
            train_i2sb_recon(spy, torch.optim.Adam(spy.parameters(), lr=1e-4), None, "cpu",
                             loader(), loader(), num_epochs=1, steps_per_epoch=2,
                             val_every_epochs=1, R=4, acs_lines=4,
                             kspace_type="measurement_awgn", online_smaps="espirit",
                             noise_std=(0.0, 0.01), val_noise_std=0.005, val_seed=0,
                             loss_type="complex-mse", tau=0.1, val_mode="full_recon",
                             val_nfe=2, guide_R=2, save_dir=d, wandb=wb,
                             tau_scale="x1_rms", tau_ref=0.5)
        finally:
            osm.online_smaps = real
        assert len(spy.guides) >= 4                       # 2 train steps + val sampler calls
        for g in spy.guides:
            cols = (g[0, 0] != 0).any(dim=0)
            assert int(cols.sum()) == W // 2, int(cols.sum())          # half the lines
        assert os.path.exists(os.path.join(d, "net_bestval.ckpt"))
        n, cap = panel_tiles(wb.last("val/recon_example"))
        assert n == 6 and "guide 2x zero-filled" in cap, (n, cap)   # + guide 2x, + full guide
        raises(ValueError, lambda: train_i2sb_recon(
            spy, torch.optim.Adam(spy.parameters()), None, "cpu", loader(), None, tau=0.1,
            tau_scale="x1_rms", save_dir=d), "tau_ref")


def _tiny_bridge_lggs(**kw):
    from models.guided_lpds import BridgeLGGS
    torch.manual_seed(0)
    base = dict(tau=0.1, K=3, M=8, C=1, P=5, s=2, Mh=4, window=1, guide_window=3, dK=2,
                lam0=0.05, attn_backend="gather", spectral_init=False, degrees=0,
                prox_degrees=1)
    return BridgeLGGS(**dict(base, **kw))


def test_bridge_lggs_is_lggs_started_at_the_bridge_state():
    """Started where LGGSNet starts (x_t = y~ + mu, the k-space preprocessing's own start) and
    at the same total noise sqrt(std_fwd^2 + sigma_n^2), BridgeLGGS IS LGGSNet; another x_t gives
    another output (the bridge state is used); the guide matters unless guided=False."""
    from models.guided_lpds import LGGSNet
    from preprocessing.kspace import kspace_pre_process
    net = _tiny_bridge_lggs()
    m = torch.zeros(1, 1, H, W)
    m[..., ::2] = 1
    m[..., W // 2 - 2:W // 2 + 2] = 1
    E = Mask(m) @ FFT2D() @ Sense(torch.from_numpy(MAPS)[None])
    g = torch.Generator().manual_seed(1)
    rnd = lambda: torch.complex(torch.randn(1, 1, H, W, generator=g),          # noqa: E731
                                torch.randn(1, 1, H, W, generator=g))
    x, guide = rnd(), rnd()
    y = E.forward(x)
    with torch.no_grad():
        ref, _ = LGGSNet.forward(net, y, guide=guide, E=E,
                                 sigma=torch.full((1, 1, 1, 1), 0.05))
        yt, _, (mu, _) = kspace_pre_process(y, E, net.pad_stride)
        out, _ = net(yt + mu, sigma=torch.tensor([0.03]), y=y, E=E,
                     sigma_n=torch.tensor([0.04]), guide=guide)         # sqrt(.03^2 + .04^2)
        assert torch.allclose(out, ref, atol=1e-5), float((out - ref).abs().max())
        other, _ = net(rnd(), sigma=torch.tensor([0.03]), y=y, E=E,
                       sigma_n=torch.tensor([0.04]), guide=guide)
        assert float((other - ref).abs().max()) > 1e-3
        noguide, _ = _tiny_bridge_lggs(guided=False)(yt + mu, sigma=torch.tensor([0.03]), y=y,
                                                      E=E, sigma_n=torch.tensor([0.04]),
                                                      guide=guide)
        assert float((noguide - ref).abs().max()) > 1e-6
    raises(ValueError, lambda: _tiny_bridge_lggs(preproc="image"), "k-space")


def test_i2sb_recon_end_to_end_bridge_lggs():
    from training.i2sb_recon import train_i2sb_recon
    import physics.online_smaps as osm
    with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as d:
        csv, _ = make_data(root)
        loader = lambda: get_paired_knee_loader(csv, [root], batch_size=1, shuffle=False,  # noqa: E731
                                                drop_last=False, scale_fac=1.0, start_slice=1,
                                                end_slice=3, num_workers=0, pad_multiple=2)
        net = _tiny_bridge_lggs()
        before = [p.detach().clone() for p in net.parameters()]
        wb = FakeWandb()
        real = osm.online_smaps
        osm.online_smaps = lambda y, mask, **kw: torch.from_numpy(MAPS)[None].expand_as(y)
        try:
            train_i2sb_recon(net, torch.optim.Adam(net.parameters(), lr=1e-3), None, "cpu",
                             loader(), loader(), num_epochs=1, steps_per_epoch=2,
                             val_every_epochs=1, R=4, acs_lines=4,
                             kspace_type="measurement_awgn", online_smaps="espirit",
                             noise_std=(0.0, 0.01), val_noise_std=0.005, val_seed=0,
                             loss_type="complex-mse", tau=0.1, val_mode="full_recon",
                             val_nfe=2, guide_R=1, save_dir=d, wandb=wb, dc_iters=2)
        finally:
            osm.online_smaps = real
        assert sum(not torch.equal(a, b) for a, b in zip(before, net.parameters())) > 0
        assert any("val/nodc_psnr" in c for c in wb.calls)
        assert os.path.exists(os.path.join(d, "net_bestval.ckpt"))


def test_guide_bridge_start_is_the_side_image_with_the_nets_guide_lines():
    """x1_source="guide": x1 is the side scan under the operator's maps, undersampled with the
    SAME line phase as the guide the net receives; and a short run trains from it."""
    from models.tgvn import BridgeTGVN
    import training.i2sb_recon as tir
    import physics.online_smaps as osm
    real = osm.online_smaps
    osm.online_smaps = lambda y, mask, **kw: torch.from_numpy(MAPS)[None].expand_as(y)
    try:
        with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as d:
            csv, _ = make_data(root)
            loader = lambda: get_paired_knee_loader(csv, [root], batch_size=1, shuffle=False,  # noqa: E731
                                                    drop_last=False, scale_fac=1.0,
                                                    side_scale_fac=2.0, start_slice=1,
                                                    end_slice=3, num_workers=0)
            net = BridgeTGVN(tau=0.1, **TINY_TGVN)
            batch = next(iter(loader()))
            meas = dict(R=4, acs_lines=4, mask_dist="uniform", mask_offset=0, center_frac=None,
                        adjust_accel=False, kspace_type="measurement_awgn", noise_std=0.0,
                        noise_dist="uniform", online_smaps="espirit", online_smaps_kws=None,
                        x1_source="guide", guide_R=2)
            x0, x1, y, E, sigma_n, organ, gt, guide = tir._measure(
                batch, net, "cpu", guide_offset="random", **meas)
            side = batch[5]
            assert guide is not None and guide.shape[1] == side.shape[1]   # TGVN: k-space guide
            want = Sense(torch.from_numpy(MAPS)[None]).adjoint(ifftc(guide))
            assert torch.allclose(x1, want, atol=1e-5)                    # same lines as the net's
            cols = (guide[0, 0] != 0).any(dim=0)
            assert int(cols.sum()) == W // 2
            full = Sense(torch.from_numpy(MAPS)[None]).adjoint(ifftc(side))
            x1_full = tir._measure(batch, net, "cpu", guide_offset=0,
                                   **dict(meas, guide_R=1))[1]
            assert torch.allclose(x1_full, full, atol=1e-5)
            wb = FakeWandb()
            tir.train_i2sb_recon(net, torch.optim.Adam(net.parameters(), lr=1e-4), None, "cpu",
                                 loader(), loader(), num_epochs=1, steps_per_epoch=2,
                                 val_every_epochs=1, R=4, acs_lines=4,
                                 kspace_type="measurement_awgn", online_smaps="espirit",
                                 noise_std=(0.0, 0.01), val_noise_std=0.005, val_seed=0,
                                 loss_type="complex-mse", tau=0.1, val_mode="full_recon",
                                 val_nfe=2, guide_R=1, save_dir=d, wandb=wb,
                                 x1_source="guide", tau_scale="x1_rms", tau_ref=0.5)
            assert any("val/psnr" in c for c in wb.calls)
    finally:
        osm.online_smaps = real


def _line_mask(R=4, acs=4, dtype=torch.float32):
    """Equispaced phase-encode lines every R plus a centre block, as a (1, 1, H, W) mask."""
    m = torch.zeros(1, 1, H, W, dtype=dtype)
    m[..., ::R] = 1
    m[..., W // 2 - acs // 2: W // 2 + acs // 2] = 1
    return m


def test_trust_projector_solves_and_differentiates():
    """trust_project: (I + s E^H E) p = r to CG precision, and its custom backward (one more
    solve; -Re<P' g, E^H E p> for s) matches finite differences."""
    from models.guided_lpds import trust_project
    maps = torch.from_numpy(MAPS)[None].to(torch.complex128)
    E = Mask(_line_mask(dtype=torch.float64)) @ FFT2D() @ Sense(maps)
    g = torch.Generator().manual_seed(0)
    r = torch.randn(2, 1, H, W, generator=g, dtype=torch.complex128)
    s = torch.tensor(7.0, dtype=torch.float64)
    p = trust_project(r, s, E, 60)
    res = (p + s * E.gram(p) - r).abs().max() / r.abs().max()
    assert float(res) < 1e-8, float(res)
    p_warm = trust_project(r, s, E, 2, p0=p)                     # a converged start stays put
    assert torch.allclose(p_warm, p, atol=1e-9)
    small = torch.randn(1, 1, 8, 8, generator=g, dtype=torch.complex128, requires_grad=True)
    Es = Mask(_line_mask(dtype=torch.float64)[..., :8, :8]) @ FFT2D()
    sd = torch.tensor(3.0, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a, b: trust_project(a, b, Es, 40), (small, sd))


def test_trust_codes_large_delta_is_lggs_and_trains_delta():
    """LGGSNet(trust_codes=True): delta -> inf makes the composite the guide itself, so the net
    equals plain LGGS with the same weights; at TGVN's delta0 it differs, delta gets a gradient,
    and P'x is solved only on adjacency-rebuild layers (dK), not every layer."""
    import models.guided_lpds as gl
    from models.guided_lpds import LGGSNet
    kw = dict(K=7, M=8, P=3, s=2, Mh=4, guide_window=3, attn_backend="gather", dK=3)
    maps = torch.from_numpy(MAPS)[None]
    E = Mask(_line_mask()) @ FFT2D() @ Sense(maps)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 1, H, W, generator=g, dtype=torch.complex64)
    guide = torch.randn(1, 1, H, W, generator=g, dtype=torch.complex64)
    y = E(x)

    def build(**extra):
        torch.manual_seed(0)
        return LGGSNet(**kw, **extra)

    def out(net):
        return net(y, guide=guide, E=E, sigma=torch.tensor(0.05))[0]

    ref = out(build()).detach()
    big = build(trust_codes=True, trust_delta0=1e6)
    assert torch.allclose(out(big), ref, atol=1e-4), float((out(big) - ref).abs().max())
    net = build(trust_codes=True)                                 # delta0 = 0.1, TGVN's
    assert abs(float(net.trust_delta()) - 0.1) < 1e-6
    calls, real = [], gl.trust_project
    gl.trust_project = lambda *a, **k: (calls.append(1), real(*a, **k))[1]
    try:
        o = out(net)
    finally:
        gl.trust_project = real
    assert not torch.allclose(o, ref, atol=1e-3)
    assert 1 < len(calls) < 1 + kw["K"], len(calls)               # P'w once + rebuild layers
    o.abs().pow(2).mean().backward()
    gd = net.trust_log_delta.grad
    assert gd is not None and torch.isfinite(gd) and float(gd.abs()) > 0, gd
    for flag in ("is_complex",):
        raises(ValueError, lambda: LGGSNet(**kw, trust_codes=True, **{flag: False}), "complex")
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import make_guided_recon_configs as gen
    assert gen.MODELS["lggs_trust"]["model"]["params"] == dict(gen.LGGS_PARAMS, trust_codes=True)


def test_tgvn_trust_cg_survives_a_large_delta():
    """Upstream TGVN's trust CG divides 0/0 once it converges exactly (delta large, C ~ I) and the
    image turns NaN (a guide-R8 run died of it, 2026-11-17). The guarded block is finite there and
    identical to upstream wherever upstream is finite; the state dict is unchanged."""
    import copy as _copy
    import models.tgvn._upstream as up
    from models.tgvn.adapter import TGVN, _GuardedTGVNBlock
    maps = torch.from_numpy(MAPS)[None]
    E = Mask(_line_mask(R=4, acs=4)) @ FFT2D() @ Sense(maps)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 1, H, W, generator=g, dtype=torch.complex64)
    side = (FFT2D() @ Sense(maps))(torch.randn(1, 1, H, W, generator=g, dtype=torch.complex64))
    torch.manual_seed(0)
    net = TGVN(guided=True, num_cascades=2, chans=8, pools=2, sens_chans=4, sens_pools=2,
               use_smaps=True, output="complex", cond_sigma=True)
    assert all(isinstance(c, _GuardedTGVNBlock) for c in net.net.cascades)
    ref = _copy.deepcopy(net)
    for m in ref.net.modules():
        if isinstance(m, _GuardedTGVNBlock):
            m.__class__ = up.TGVN_Block
    run = lambda n: n(E(x), E=E, sigma=torch.tensor(0.0), guide=side)[0]       # noqa: E731
    with torch.no_grad():
        assert torch.equal(run(net), run(ref))                                    # delta = 0.1
        for n in (net, ref):
            n.net.delta.fill_(1e6)
        assert not torch.isfinite(run(ref)).all()          # the upstream failure, reproduced
        assert torch.isfinite(run(net)).all()
    assert set(net.state_dict()) == set(ref.state_dict())


def _joint_net(**over):
    from models.joint_lggs import JointLGGSNet
    kw = dict(K=4, K0=2, M=8, P=3, s=2, Mh=4, window=3, attn_backend="gather", dK=2)
    kw.update(over)
    torch.manual_seed(0)
    return JointLGGSNet(**kw)


def test_joint_lggs_structure_warmup_and_gradients():
    """JointLGGSNet: per-contrast (grouped) codes; the guide operator carries the guide's own
    lines; with K0 = K (all warm-up) the target ignores the guide entirely, with joint layers it
    does not; both reconstructions come back; gradients reach both dictionaries and the W's."""
    from models.joint_lggs import JointLGGSNet
    maps = torch.from_numpy(MAPS)[None]
    E = Mask(_line_mask(R=4, acs=4)) @ FFT2D() @ Sense(maps)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 1, H, W, generator=g, dtype=torch.complex64)
    w = torch.randn(1, 1, H, W, generator=g, dtype=torch.complex64)
    gmask = torch.roll(_line_mask(R=4, acs=0), 2, dims=-1)        # complementary lines, no ACS
    side = gmask * (FFT2D() @ Sense(maps))(w)
    y = E(x)
    sig = torch.tensor(0.05)

    Eg = JointLGGSNet.guide_operator(E, side)
    from operators.accessors import get_mask
    assert torch.equal(get_mask(Eg)[0, 0, 0].bool(), gmask[0, 0, 0].bool())

    net = _joint_net()
    a = net.layers[0].analysis(torch.cat([x, torch.zeros_like(x)], dim=1))
    assert a[:, net.M:].abs().max() == 0 and a[:, :net.M].abs().max() > 0   # untied per contrast

    xh, extra = net(y, E=E, sigma=sig, guide=side)
    assert xh.shape == (1, 1, H, W) and extra["guide_recon"].shape == (1, 1, H, W)
    side2 = gmask * (FFT2D() @ Sense(maps))(torch.randn(1, 1, H, W, generator=g,
                                                         dtype=torch.complex64))
    assert not torch.allclose(net(y, E=E, sigma=sig, guide=side2)[0], xh, atol=1e-6)
    indep = _joint_net(K0=4)                                       # all LPDS: no cross-talk
    assert torch.allclose(indep(y, E=E, sigma=sig, guide=side)[0],
                          indep(y, E=E, sigma=sig, guide=side2)[0], atol=1e-6)

    (xh.abs().pow(2).mean() + extra["guide_recon"].abs().pow(2).mean()).backward()
    an = net.layers[-2].analysis            # the LAST layer's z is never read: no gradient there
    gw = torch.complex(an.conv_real.weight.grad, an.conv_imag.weight.grad)
    assert gw[:net.M].abs().sum() > 0 and gw[net.M:].abs().sum() > 0
    th = net.layers[-1].prox.prox.Wtheta
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in th.parameters())
    assert net.layers[-1].prox.prox.Wtheta is net.layers[-2].prox.prox.Wtheta    # tied
    net.project()
    raises(ValueError, lambda: _joint_net(K0=5), "K0")
    raises(ValueError, lambda: net(y, E=E, sigma=sig, guide=None), "side k-space")


def test_joint_lggs_cell_config():
    """The generator's joint_lggs cell at an equally accelerated guide: complementary validation
    lines (guide_val_offset = R_g / 2, recon cells only), every key a train_recon argument, and
    the model block builds (shrunk, on the gather backend)."""
    from models import build_model
    with tempfile.TemporaryDirectory() as out:
        subprocess.run([sys.executable, os.path.join(REPO, "scripts", "make_guided_recon_configs.py"),
                        "--out", out, "--models", "joint_lggs", "lggs", "guide_split_joint",
                        "guide_split_joint_sym_glogit_gacs", "tgvn_c6_ownmaps_gacs",
                        "guide_split_joint_sym_glogit_gacs_walsh", "--guide-accels", "1", "8"],
                       check=True, cwd=REPO, stdout=subprocess.DEVNULL)
        cfgs = {n: json.load(open(os.path.join(out, "knee", "guided", f"{n}.json")))
                for n in ("joint_lggs_R8_g8", "lggs_R8_g8", "lggs_R8_g1", "guide_split_joint_R8_g8",
                          "guide_split_joint_sym_glogit_gacs_R8_g8",
                          "guide_split_joint_sym_glogit_gacs_R8_g1",
                          "tgvn_c6_ownmaps_gacs_R8_g8", "guide_split_joint_sym_glogit_gacs_walsh_R8_g8")}
    from training.joint_recon import train_joint_recon
    cfg = cfgs["joint_lggs_R8_g8"]
    assert cfg["model"]["type"] == "JointLGGS" and cfg["task"] == "joint_recon"
    assert cfg["training"]["guide_loss_weight"] == 1.0
    assert (cfg["mri"]["guide_R"], cfg["mri"]["guide_val_offset"]) == (8, 4)
    assert cfgs["lggs_R8_g8"]["mri"]["guide_val_offset"] == 4
    assert "guide_val_offset" not in cfgs["lggs_R8_g1"]["mri"]        # fully sampled: no key
    # the *_gacs cells: a guide ACS block; the joint recon calibrates the guide's own maps on it,
    # TGVN (upstream's method) keeps its own, so its recon config carries no guide_smaps
    gl = cfgs["guide_split_joint_sym_glogit_gacs_R8_g8"]
    assert (gl["mri"]["guide_acs_lines"], gl["mri"]["guide_smaps"]) == (15, "online")
    assert gl["model"]["params"]["guide_logit0"] == -4.0 and gl["model"]["params"]["sym_keys"]
    tg = cfgs["tgvn_c6_ownmaps_gacs_R8_g8"]["mri"]
    assert tg["guide_acs_lines"] == 15 and "guide_smaps" not in tg
    g1 = cfgs["guide_split_joint_sym_glogit_gacs_R8_g1"]["mri"]      # fully sampled: no ACS key
    assert g1["guide_acs_lines"] == 0 and "guide_smaps" not in g1
    # the Walsh ablation: the gacs cell with Walsh maps for the operator and the guide's own maps
    gw = cfgs["guide_split_joint_sym_glogit_gacs_walsh_R8_g8"]
    assert gw["mri"]["online_smaps"] == "walsh" and gw["mri"]["guide_smaps"] == "online"
    assert gw["mri"]["online_smaps_kws"] == dict(walsh_ks=5, walsh_stride=2, window="box")
    assert gl["mri"]["online_smaps"] == "espirit"
    params = inspect.signature(train_joint_recon).parameters
    for c in (cfg, cfgs["guide_split_joint_R8_g8"], gl, gw):
        assert c["task"] == "joint_recon"
        for block in ("training", "mri", "paths"):
            for k in c[block]:
                if block == "training" and k in TRAIN_PY_KEYS:
                    continue
                assert k in params, f"{block}.{k} is not a train_joint_recon argument"
    gs = cfgs["guide_split_joint_R8_g8"]["model"]
    assert gs["type"] == "GuideSplit" and gs["params"]["joint"] is True
    small = dict(cfg["model"]["params"], K=3, K0=1, M=8, P=3, Mh=4, window=3,
                 attn_backend="gather")
    net = build_model({"model": {"type": "JointLGGS", "params": small}})
    assert net.K0 == 1 and net.guide_domain == "kspace"


def test_train_joint_recon_end_to_end():
    """train_joint_recon: an accelerated k-space guide, BOTH losses (target + guide), validation
    of both images against their zero-filled floors, checkpoints at validation."""
    import physics.online_smaps as osm
    from training.joint_recon import train_joint_recon
    with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as d:
        csv, maps = make_data(root)
        loader = lambda: get_paired_knee_loader(csv, [root], batch_size=1, shuffle=False,
                                                drop_last=False, scale_fac=1.0, start_slice=1,
                                                end_slice=3, num_workers=0)
        real = osm.online_smaps
        osm.online_smaps = lambda y, mask, **kw: torch.full_like(y, C ** -0.5)  # no LAPACK here
        try:
            net = _joint_net()
            import training.joint_recon as jr
            jr.wandb_image = _raw_image             # keep the panel, as the recon loops' tests do
            wb = FakeWandb()
            wb.Image = None                         # the loop logs a panel only when wandb has Image
            train_joint_recon(net, torch.optim.Adam(net.parameters(), lr=1e-4), None, "cpu",
                              loader(), loader(), wandb=wb, num_epochs=1, steps_per_epoch=2,
                              val_every_epochs=1, R=4, acs_lines=4, online_smaps="espirit",
                              guide_R=4, guide_val_offset=2, guide_loss_weight=0.5,
                              noise_std=(0.0, 0.001), val_seed=0, save_dir=d)
            # joint GuideSplit (the side k-space as its guide), loss and metrics on the support
            from models.guide_split import GuideSplitNet
            gs = GuideSplitNet(K=2, M=8, Ms=6, P=5, s=2, Mh=4, guide_window=5, k_Mh=4, joint=True)
            wb_gs = FakeWandb()
            train_joint_recon(gs, torch.optim.Adam(gs.parameters(), lr=1e-4), None, "cpu",
                              loader(), loader(), wandb=wb_gs, num_epochs=1, steps_per_epoch=2,
                              val_every_epochs=1, R=4, acs_lines=4, online_smaps="espirit",
                              guide_R=4, guide_val_offset=2, use_organ_mask=True,
                              noise_std=(0.0, 0.001), val_seed=0, save_dir=os.path.join(d, "gs"))
            assert any("val/guide_psnr" in c for c in wb_gs.calls)
            # the guide's OWN maps (guide_smaps "online"): calibrated on its ACS block (6 lines,
            # the target's 4), handed to the net as E_g, and the guide logits / symmetric keys on
            seen_acs = []
            osm.online_smaps = lambda y, mask, **kw: (seen_acs.append(kw.get("acs_lines")),
                                                      torch.full_like(y, C ** -0.5))[1]
            gl = GuideSplitNet(K=3, M=8, Ms=6, P=5, s=2, Mh=4, guide_window=5, k_Mh=4,
                               joint=True, sym_keys=True, guide_logit0=-4.0)
            got_E_g = []
            fwd = gl.forward
            gl.forward = lambda *a, **k: (got_E_g.append(k.get("E_g") is not None), fwd(*a, **k))[1]
            wb_gl = FakeWandb()
            train_joint_recon(gl, torch.optim.Adam(gl.parameters(), lr=1e-4), None, "cpu",
                              loader(), loader(), wandb=wb_gl, num_epochs=1, steps_per_epoch=2,
                              val_every_epochs=1, R=4, acs_lines=4, online_smaps="espirit",
                              guide_R=4, guide_val_offset=2, guide_acs_lines=6,
                              guide_smaps="online", use_organ_mask=True,
                              noise_std=(0.0, 0.001), val_seed=0, save_dir=os.path.join(d, "gl"))
            assert 6 in seen_acs and 4 in seen_acs and got_E_g and all(got_E_g)
            assert any("val/guide_psnr" in c for c in wb_gl.calls)
            raises(ValueError, lambda: train_joint_recon(
                gl, None, None, "cpu", loader(), None, num_epochs=1, steps_per_epoch=1, R=4,
                acs_lines=4, online_smaps="espirit", guide_R=4, guide_smaps="online",
                save_dir=d), "guide_acs_lines")

            class NoGuideRecon(torch.nn.Module):          # a net that reconstructs no guide
                guided, guide_domain, pad_stride = True, "kspace", 1

                def forward(self, y, E=None, sigma=None, guide=None):
                    return E.adjoint(y), {}

            raises(ValueError, lambda: train_joint_recon(
                NoGuideRecon(), None, None, "cpu", loader(), None, num_epochs=1,
                steps_per_epoch=1, R=4, acs_lines=4, online_smaps="espirit", guide_R=4,
                save_dir=d), "guide_recon")
        finally:
            osm.online_smaps = real
        logged = {k for c in wb.calls for k in c}
        for k in ("train/loss_target", "train/loss_guide", "val/psnr", "val/guide_psnr",
                  "val/zf_psnr", "val/guide_zf_psnr"):
            assert k in logged, k
        assert os.path.exists(os.path.join(d, "net.ckpt"))
        assert os.path.exists(os.path.join(d, "net_bestval.ckpt"))
        # the val panel goes through wandb_image: in [0, 1] it must come out 0..255 (wandb >= 0.29
        # casts floats straight to uint8, which logged it black)
        from visualization.wandb_image import to_uint8_image
        panel, caption = wb.last("val/recon_example")
        assert "guide recon" in caption and to_uint8_image(panel).max() > 1
        gpanel, gcap = wb.last("val/guide_example")
        assert "fully sampled" in gcap and "no ACS" in gcap and "R=4" in gcap
        assert to_uint8_image(gpanel).max() > 1
        assert panel_tiles((panel, caption))[0] == 5 and panel_tiles((gpanel, gcap))[0] == 4


def test_train_joint_recon_guide_only():
    """guide_only (the two-stage control's first stage): an UNGUIDED net trained on the guide's
    own measurement alone -- E_g on the guide's online maps, sigma 0 -- the guide loss only, the
    best checkpoint by guide val PSNR; refused without the guide's own maps."""
    import physics.online_smaps as osm
    from models import build_model
    from training.joint_recon import train_joint_recon
    from operators.accessors import get_mask
    with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as d:
        csv, maps = make_data(root)
        loader = lambda: get_paired_knee_loader(csv, [root], batch_size=1, shuffle=False,
                                                drop_last=False, scale_fac=1.0, start_slice=1,
                                                end_slice=3, num_workers=0)
        real = osm.online_smaps
        osm.online_smaps = lambda y, mask, **kw: torch.full_like(y, C ** -0.5)
        try:
            net = build_model({"model": {"type": "MGLPDSNet", "params": dict(
                M=8, C=1, P=5, s=2, K=2, is_complex=True, preproc="kspace")}})
            seen = []
            fwd = net.forward
            net.forward = lambda y, E=None, sigma=None: (seen.append(
                (y.shape, float(sigma.abs().max()), int(get_mask(E)[0, 0, 0].sum()))),
                fwd(y, E=E, sigma=sigma))[1]
            wb = FakeWandb()
            train_joint_recon(net, torch.optim.Adam(net.parameters(), lr=1e-4), None, "cpu",
                              loader(), loader(), wandb=wb, num_epochs=1, steps_per_epoch=2,
                              val_every_epochs=1, R=4, acs_lines=4, online_smaps="espirit",
                              guide_R=4, guide_val_offset=2, guide_acs_lines=4,
                              guide_smaps="online", guide_only=True, use_organ_mask=True,
                              noise_std=(0.0, 0.01), val_seed=0, save_dir=d)
            assert seen and all(sg == 0.0 for _, sg, _ in seen)      # the guide is not noised
            W = seen[0][0][-1]
            assert all(nl < W for _, _, nl in seen)                    # the guide's lines
            logged = {k: v for c in wb.calls for k, v in c.items()}
            assert logged["train/loss_target"] == 0.0 and logged["train/loss_guide"] > 0
            assert "val/guide_psnr" in logged
            for k in ("val/psnr", "val/ssim", "val/zf_psnr", "val/zf_ssim"):
                assert k not in logged, k                     # no target: no target metrics
            ck = torch.load(os.path.join(d, "net_bestval.ckpt"), weights_only=False)
            assert abs(ck["best_val_loss"] + logged["val/guide_psnr"]) < 1e-4
            raises(ValueError, lambda: train_joint_recon(
                net, None, None, "cpu", loader(), None, num_epochs=1, steps_per_epoch=1, R=4,
                acs_lines=4, online_smaps="espirit", guide_R=4, guide_acs_lines=4,
                guide_only=True, save_dir=d), "guide_smaps")
        finally:
            osm.online_smaps = real


def test_two_stage_and_learned_maps_cell_configs():
    """lpdsnet_guide_gacs (joint_recon, guide_only, the guide's own maps), its frozen use in
    guide_split_twostage_gacs (the stage-1 cell's block and best checkpoint at the same R_g, the
    maps it was trained with) and the learned-maps joint cell; every key a trainer argument."""
    from training.joint_recon import train_joint_recon
    from training.recon import train_recon
    with tempfile.TemporaryDirectory() as out:
        subprocess.run([sys.executable, os.path.join(REPO, "scripts", "make_guided_recon_configs.py"),
                        "--out", out, "--support-mask", "--models", "lpdsnet_guide_gacs",
                        "guide_split_twostage_gacs", "guide_split_joint_sym_glogit_gacs_sme",
                        "--guide-accels", "4"], check=True, cwd=REPO, stdout=subprocess.DEVNULL)
        subprocess.run([sys.executable, os.path.join(REPO, "scripts", "make_guided_recon_configs.py"),
                        "--out", out, "--support-mask", "--models", "guide_split_ms32_dualcdl_sme",
                        "guide_split_ms32_dualcdl", "--guide-accels", "1"], check=True, cwd=REPO,
                       stdout=subprocess.DEVNULL)
        g1 = {n: json.load(open(os.path.join(out, "knee", "guided", f"{n}_R8_g1.json")))
              for n in ("guide_split_ms32_dualcdl_sme", "guide_split_ms32_dualcdl")}
        cfgs = {n: json.load(open(os.path.join(out, "knee", "guided", f"{n}_R8_g4.json")))
                for n in ("lpdsnet_guide_gacs", "guide_split_twostage_gacs",
                          "guide_split_joint_sym_glogit_gacs_sme")}
    st1, st2, sme = (cfgs[n] for n in ("lpdsnet_guide_gacs", "guide_split_twostage_gacs",
                                       "guide_split_joint_sym_glogit_gacs_sme"))
    assert st1["task"] == "joint_recon" and st1["training"]["guide_only"] is True
    assert (st1["training"]["planar_state"], st1["training"]["complex_conv"]) == (True, "planar")
    assert (st1["mri"]["guide_acs_lines"], st1["mri"]["guide_smaps"]) == (15, "online")
    gn = st2["model"]["params"]["guide_net"]
    assert st2["task"] == "recon" and gn["model"] == st1["model"]
    assert gn["ckpt"] == st1["paths"]["save_dir"] + "/net_bestval.ckpt"
    assert gn["guide_acs_lines"] == 15 == st2["mri"]["guide_acs_lines"]
    assert (gn["online_smaps"], gn["online_smaps_kws"]) == (st1["mri"]["online_smaps"],
                                                            st1["mri"]["online_smaps_kws"])
    assert st2["mri"]["guide_val_offset"] == st1["mri"]["guide_val_offset"] == 2
    assert st2["model"]["params"]["gate_dK"] == 1 and "joint" not in st2["model"]["params"]
    assert sme["model"]["params"]["sens_net"] == dict(chans=8, pools=4, source="kspace",
                                                      phase_ref="acs")
    assert sme["model"]["params"]["gate_dK"] == 5
    a, b = (g1[n] for n in ("guide_split_ms32_dualcdl_sme", "guide_split_ms32_dualcdl"))
    assert a["task"] == "recon" and a["mri"] == b["mri"] and a["mri"]["guide_R"] == 1
    assert a["model"]["params"] == dict(b["model"]["params"], sens_net=sme["model"]["params"]
                                        ["sens_net"])
    for c, fn in ((st1, train_joint_recon), (sme, train_joint_recon), (st2, train_recon),
                  (a, train_recon)):
        params = inspect.signature(fn).parameters
        for block in ("training", "mri", "paths"):
            for k in c[block]:
                if block == "training" and k in TRAIN_PY_KEYS:
                    continue
                assert k in params, f"{block}.{k} is not a {fn.__name__} argument"


def test_guide_map_phase_alignment():
    """align_map_phase: maps that differ from the reference by a per-pixel phase come back as the
    reference (the guide keeps the target's phase convention); orthogonal pixels are untouched."""
    from training.joint_recon import align_map_phase
    g = torch.Generator().manual_seed(4)
    ref = torch.randn(2, 5, 6, 7, dtype=torch.complex64, generator=g)
    phi = torch.rand(2, 1, 6, 7, generator=g) * 6.28
    maps = ref * torch.polar(torch.ones_like(phi), phi)
    assert torch.allclose(align_map_phase(maps, ref), ref, atol=1e-5)
    zero = torch.zeros_like(ref)
    assert torch.equal(align_map_phase(maps, zero), maps)


def test_loader_volumes_filter():
    """`volumes=` keeps exactly the named PDFS volumes, in the order given (what dump_eval
    passes every run), and refuses a name that is not a usable pair."""
    with tempfile.TemporaryDirectory() as root:
        csv, _ = make_data(root)
        ds = PairedKneeDataset(csv, root, volumes=["pdfs2", "pdfs0.h5"], start_slice=1,
                               end_slice=3, enumerate_slices=True)
        assert ds.files == ["pdfs2.h5", "pdfs0.h5"], ds.files
        assert [ds.item_id(i) for i in range(len(ds))] == \
            [("pdfs2", 1), ("pdfs2", 2), ("pdfs0", 1), ("pdfs0", 2)]
        raises(ValueError, lambda: PairedKneeDataset(csv, root, volumes=["pdfs9"]), "pdfs9")
        raises(ValueError, lambda: PairedKneeDataset(csv, root, volumes=["pdfs3"]), "pdfs3")


class _Adjoint(torch.nn.Module):
    """An UNGUIDED stand-in net (no `guide` argument): returns E^H y."""
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.ones(()))

    def forward(self, y, E=None, sigma=None):
        return self.w * E.adjoint(y)


def test_dump_eval_guided_end_to_end():
    """scripts/dump_eval.py on paired data: a guided net (LGGS) gets the same guide as in
    training validation, an unguided one none; both dumps store the SAME fully-sampled side
    scan as `guide`, and the viewer reads it as a shared `@guide` column."""
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import argparse
    import dump_eval as de
    import figures.common as fc
    import physics.online_smaps as osm
    from evaluation.metrics import build_metrics
    from models.guided_lpds import LGGSNet

    with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as out:
        csv, _ = make_data(root)
        smap_root = make_maps(root, os.path.join(root, "maps"))
        cfg = {"task": "recon", "model": {"type": "LGGSNet"},
               "data": {"val": {"name": "fastmri_paired", "split_csv": csv,
                                "kspace_roots": [root], "scale_fac": 1.0, "start_slice": 1,
                                "end_slice": 2, "target": "sense", "smap_root": smap_root,
                                "organ_mask_source": "smaps", "batch_size": 1,
                                "num_workers": 0}},
               "mri": {"R": 4, "acs_lines": 4, "kspace_type": "measurement_awgn",
                       "online_smaps": "espirit", "guide_R": 1, "guide_val_offset": None},
               "training": {"val_kspace_type": "measurement_awgn", "use_organ_mask": True,
                            "val_noise_std": 0.0}}
        vols = de.resolve_volumes(cfg["data"]["val"], None, 2)
        assert vols == ["pdfs0", "pdfs1"], vols
        args = argparse.Namespace(slices="1:3", workers=0, seed=0, limit=None,
                                  ckpt="net_bestval.ckpt")
        metrics = build_metrics(["psnr"])

        real = osm.online_smaps
        osm.online_smaps = lambda y, mask, **kw: torch.full_like(y, C ** -0.5)  # no LAPACK here
        try:
            torch.manual_seed(0)
            lggs = Spy(LGGSNet(K=2, M=8, P=3, s=2, Mh=4, guide_window=3,
                               attn_backend="gather")).eval()
            nets = {"lggs_R4_g1": lggs, "adj_R4": _Adjoint()}
            for name, net in nets.items():
                d = os.path.join(out, name)
                n = de.dump_run(d, cfg, net, 1, 7, args, vols, metrics, 0.0,
                                os.path.join(d, "eval_dump"))
                assert n == 4, (name, n)
        finally:
            osm.online_smaps = real
        assert lggs.guides == [(1, 1, H, W)] * 4, lggs.guides

        expected = {}
        for v in vols:                         # the PD scan through the operator's (flat) maps
            with h5py.File(os.path.join(root, v.replace("pdfs", "pd") + ".h5")) as f:
                k = torch.from_numpy(f["kspace"][1:3])
            expected[v] = (ifftc(k) * C ** -0.5).sum(dim=1).numpy()
        for name in nets:
            for v in vols:
                with h5py.File(os.path.join(out, name, "eval_dump", v + ".h5")) as f:
                    for ds in ("reference", "recon", "zero_filled", "guide", "organ_mask",
                               "sampling_mask", "slice_index", "psnr_slice"):
                        assert ds in f, (name, v, ds)
                    assert f["guide"].shape == (2, H, W)
                    org = f["organ_mask"][()]
                    assert np.allclose(f["guide"][()], expected[v] * org, atol=1e-5), (name, v)
                    assert list(f["slice_index"][()]) == [1, 2]
                    assert f.attrs["ckpt"] == "net_bestval.ckpt"
                    assert f.attrs["guide_R"] == 1.0 and f.attrs["guide_val_offset"] == 0.0

        # dump_eval --ckpt: a run with only net_bestval.ckpt is found under that name only
        d = os.path.join(out, "lggs_R4_g1")
        with open(os.path.join(d, "config.json"), "w") as f:
            json.dump(cfg, f)
        open(os.path.join(d, "net_bestval.ckpt"), "wb").close()
        assert de.find_runs(out, ckpt="net_bestval.ckpt") == [d]
        assert de.find_runs(out) == []

        fc.DUMP_ROOT = out
        fc.COLUMNS = [("Zero-filled", "@zero_filled"), ("Guide", "@guide"),
                      ("LGGS", "lggs_R4_g1"), ("Adjoint", "adj_R4"), ("Ground truth", None)]
        fc._CACHE.clear()
        assert fc.volumes() == vols, fc.volumes()
        g = fc.load("@guide", "pdfs0")
        assert g.img.shape == (2, H, W) and float(g.img.max()) > 0
        assert np.allclose(g.img, fc.load("adj_R4:guide", "pdfs0").img)


def main():
    tests = sorted((n, f) for n, f in globals().items() if n.startswith("test_") and callable(f))
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  ok    {name}")
        except Exception as e:                                             # noqa: BLE001
            failed += 1
            import traceback
            traceback.print_exc(limit=8)
            print(f"  FAIL  {name}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
