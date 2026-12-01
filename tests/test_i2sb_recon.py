# -*- coding: utf-8 -*-
"""I2SB for MRI reconstruction (sb/i2sb_recon.py, models/sb_recon_unet.py, training/i2sb_recon.py)
on synthetic multicoil data.

Run with `python -m tests.test_i2sb_recon` or pytest.

Pinned:
  * the complex bridge: x1 = E^H y, forward_sample at step 0 is ~x0, and the reverse sampler
    driven by an ORACLE regressor lands on x0 -- complex noise and all;
  * SBReconUnet's planar round trip (complex in, complex out) and its guard rails;
  * the training loop runs, updates the net, writes net.ckpt (latest, resumable) and
    net_bestval.ckpt ONLY at validation (and after the last epoch), samples net.ckpt through its
    EMA, and refuses a schedule mismatch and an embedding it cannot use;
  * the shipped configs: every key reaches train_i2sb_recon exactly once, and the model builds.

Runs locally on torch 1.12 with the same stubs as tests/test_train_unsb.py.
"""
import inspect
import json
import os
import sys
import tempfile
import types

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

if "weights_only" not in inspect.signature(torch.load).parameters:    # torch 1.12 (local only)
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

    def _make_grid(t, nrow=8, **k):
        t = t if t.ndim == 4 else t[None]
        rows = [torch.cat(list(t[i:i + nrow]), dim=-1) for i in range(0, len(t), nrow)]
        return torch.cat(rows, dim=-2)

    _tvu.make_grid, _tvu.save_image, _tv.utils = _make_grid, (lambda *a, **k: None), _tvu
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

try:                                    # `training/__init__` imports every trainer; skip it locally
    import training  # noqa: F401
except Exception:                       # noqa: BLE001
    for _k in [k for k in sys.modules if k == "training" or k.startswith("training.")]:
        del sys.modules[_k]
    _pkg = types.ModuleType("training")
    _pkg.__path__ = [os.path.join(REPO, "training")]
    sys.modules["training"] = _pkg

from operators import Mask, FFT2D, Sense                                   # noqa: E402
from physics.mask import get_mask_cached                                   # noqa: E402
from sb.base import build_schedule, forward_sample                         # noqa: E402
from sb.i2sb_recon import (acs_lines_mask, bridge_start, cg_data_consistency,  # noqa: E402
                           i2sb_recon_sample)
from models.sb_recon_unet import SBReconUnet, to_planar, from_planar       # noqa: E402
from training.i2sb_recon import train_i2sb_recon                           # noqa: E402

TAU, N, H, NC = 0.1, 1000, 32, 4
MRI = dict(R=4, acs_lines=4, kspace_type="simulated", mask_dist="uniform")


class FakeWandb:
    def __init__(self):
        self.calls = []

    def log(self, d, step=None):
        self.calls.append((step, d))

    def keys(self):
        return {k for _, d in self.calls for k in d}


def phantom(n, seed=0):
    """(kspace, smaps, image, mask, pad_hw) like the fastMRI recon loader, unit-RSS maps."""
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, H))
    disk = ((yy ** 2 + xx ** 2) < 0.6).float()
    mag = disk * (0.5 + 0.5 * torch.rand(n, 1, H, H, generator=g))
    phase = 0.3 * torch.randn(n, 1, 1, 1, generator=g)
    image = (mag * torch.exp(1j * phase)).to(torch.complex64)
    smaps = torch.randn(n, NC, H, H, generator=g) + 1j * torch.randn(n, NC, H, H, generator=g)
    smaps = (smaps / smaps.abs().pow(2).sum(1, keepdim=True).sqrt()).to(torch.complex64)
    kspace = torch.zeros(n, NC, H, H, dtype=torch.complex64)
    mask = torch.ones(n, 1, H, H, dtype=torch.bool)
    pad_hw = torch.tensor([[H, H]] * n)
    return kspace, smaps, image, mask, pad_hw


def loader(n=4, bs=2, seed=0):
    return DataLoader(TensorDataset(*phantom(n, seed)), batch_size=bs, shuffle=False)


def make_net(seed=0, tau=TAU, cond_x1=True):
    torch.manual_seed(seed)
    return SBReconUnet(cond_x1=cond_x1, model_channels=32, num_res_blocks=1, channel_mult=(1, 2),
                       attention_resolutions=(16,), image_size=H, num_head_channels=32,
                       kind="brownian", tau=tau, n_points=N)


def operator(smaps, image):
    mask = get_mask_cached(image, R=MRI["R"], acs_lines=MRI["acs_lines"], mode="uniform")
    return Mask(mask) @ FFT2D() @ Sense(smaps)


def raises(exc, fn, needle=""):
    try:
        fn()
    except exc as e:
        assert needle in str(e), f"{needle!r} not in {e}"
        return
    raise AssertionError(f"{exc.__name__} not raised")


def run(net, save_dir, num_epochs=2, start_epoch=0, wandb=None, **kw):
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    args = dict(num_epochs=num_epochs, steps_per_epoch=2, val_every_epochs=1, accum_steps=2,
                ema_decay=0.9, noise_std=(0.0, 0.01), val_noise_std=0.005, val_seed=0,
                kind="brownian", tau=TAU, n_points=N, val_mode="full_recon", val_nfe=2,
                save_dir=save_dir, **MRI)
    args.update(kw)
    return train_i2sb_recon(net, opt, None, "cpu", loader(), loader(n=2, seed=1),
                            wandb=wandb, start_epoch=start_epoch, **args)


# ---------------------------------------------------------------------------------------------
def test_planar_round_trip():
    x = torch.randn(2, 1, 8, 8, dtype=torch.complex64)
    p = to_planar(x)
    assert p.shape == (2, 2, 8, 8) and not p.is_complex()
    assert torch.equal(from_planar(p), x)


def test_adapter_is_complex_in_complex_out_and_guards():
    net = make_net()
    sched = build_schedule(kind="brownian", tau=TAU, n_points=N)
    x = torch.randn(2, 1, H, H, dtype=torch.complex64)
    out, _ = net(x, sigma=sched.std_fwd[[3, 500]].view(-1, 1, 1, 1), x1=x)
    assert out.shape == x.shape and out.is_complex()
    raises(TypeError, lambda: net(x.real, sigma=sched.std_fwd[:2], x1=x), "complex")
    raises(ValueError, lambda: net(x, sigma=sched.std_fwd[:2]), "needs x1")
    raises(ValueError, lambda: SBReconUnet(C=4), "sets the UNet's C")
    out, _ = make_net(cond_x1=False)(x, sigma=sched.std_fwd[:2])          # no x1 needed
    assert out.shape == x.shape


def test_bridge_start_is_the_adjoint_and_step0_is_x0():
    _, smaps, image, _, _ = phantom(2)
    E = operator(smaps, image)
    y = E(image)
    x1 = bridge_start(y, E)
    assert torch.allclose(x1, E.adjoint(y))
    raises(ValueError, lambda: bridge_start(y, E, "cg"), "not supported")
    sched = build_schedule(kind="brownian", tau=TAU, n_points=N)
    xt = forward_sample(sched, torch.zeros(2, dtype=torch.long), image, x1, deterministic=True)
    assert (xt - image).abs().max() < 1e-2 * image.abs().max()
    # complex bridge noise has total std std_sb: E|eps|^2 = 1
    xt = forward_sample(sched, torch.full((2,), N // 2, dtype=torch.long), image, image)
    from sb.base import bridge_coeffs
    std = float(bridge_coeffs(sched)[2][N // 2])
    emp = float((xt - image).abs().pow(2).mean().sqrt())
    assert abs(emp / std - 1) < 0.05, (emp, std)


def test_oracle_regressor_samples_to_x0():
    _, smaps, image, _, _ = phantom(2)
    E = operator(smaps, image)
    y = E(image)
    sched = build_schedule(kind="brownian", tau=TAU, n_points=N)

    def oracle(x_t, sigma=None, **_):
        return image, None

    for posterior in ("ddpm", "interpolant"):
        torch.manual_seed(0)
        rec, xs, preds = i2sb_recon_sample(oracle, y, E, sched, nfe=10, posterior=posterior,
                                           verbose=False)
        assert rec.is_complex() and rec.shape == image.shape
        err = float((rec - image).abs().max() / image.abs().max())
        assert err < 0.05, (posterior, err)


def test_training_loop_updates_and_checkpoints():
    with tempfile.TemporaryDirectory() as d:
        net = make_net()
        before = [p.detach().clone() for p in net.parameters()]
        wb = FakeWandb()
        run(net, d, wandb=wb)
        changed = sum(not torch.equal(a, b) for a, b in zip(before, net.parameters()))
        assert changed > 0
        assert sorted(f for f in os.listdir(d) if f.endswith(".ckpt")) == \
            ["net.ckpt", "net_bestval.ckpt"], os.listdir(d)          # no net_ema / net_last
        # net.ckpt: the LATEST validation's state, whatever its score -- the final step here --
        # resumable (optimizer, scheduler slot, EMA) and carrying that validation's -PSNR
        last = torch.load(os.path.join(d, "net.ckpt"), map_location="cpu", weights_only=False)
        assert last["step"] == 2 * 2, last["step"]                   # 2 epochs x 2 steps
        assert last["optimizer_state_dict"] is not None and last["ema_state_dict"] is not None
        psnrs = [c[1]["val/psnr"] for c in wb.calls if "val/psnr" in c[1]]
        assert abs(-last["best_val_loss"] - psnrs[-1]) < 1e-4
        # the LIVE weights (training continues from them), not the average
        live = dict(net.named_parameters())
        assert all(torch.equal(v, live[k].detach()) for k, v in last["model_state_dict"].items()
                   if k in live)
        keys = wb.keys()
        for k in ("train/loss", "val/psnr", "val/zf_psnr", "val/recon_example"):
            assert k in keys, (k, sorted(keys))


def test_checkpoints_only_at_validation():
    """Every write happens at a validation step, or after the last epoch: none on the epochs
    between, however much the train loss improves (bigpurple's scratch, 2026-11-10)."""
    from training.common import save_ckpt
    from training.i2sb_recon import load_sampling_weights
    writes = []

    def counting_save(path, **kw):
        writes.append((os.path.basename(path), kw["step"]))
        return save_ckpt(path, **kw)

    with tempfile.TemporaryDirectory() as d:
        net = make_net()
        # 5 epochs x 2 steps, validation every 2 epochs -> validations at steps 4 and 8, the
        # last epoch ends at step 10 (not a validation)
        run(net, d, num_epochs=5, val_every_epochs=2, save_ckpt_fn=counting_save)
        steps = {s for _, s in writes}
        assert steps <= {4, 8, 10}, writes
        assert [s for f, s in writes if f == "net.ckpt"] == [4, 8, 10], writes
        assert all(s in (4, 8) for f, s in writes if f == "net_bestval.ckpt"), writes

        # sampling from net.ckpt uses its EMA, net_bestval.ckpt its (already averaged) weights
        ck = torch.load(os.path.join(d, "net.ckpt"), map_location="cpu", weights_only=False)
        fresh = make_net()
        load_sampling_weights(fresh, os.path.join(d, "net.ckpt"))
        named = [(k, p) for k, p in fresh.named_parameters() if p.is_floating_point()]
        assert len(named) == len(ck["ema_state_dict"]["shadow"])
        assert all(torch.equal(p.detach(), sh)
                   for (_, p), sh in zip(named, ck["ema_state_dict"]["shadow"]))
        assert any(not torch.equal(p.detach(), ck["model_state_dict"][k])
                   for k, p in named)                                # i.e. not the live ones
        bv = torch.load(os.path.join(d, "net_bestval.ckpt"), map_location="cpu",
                        weights_only=False)
        load_sampling_weights(fresh, os.path.join(d, "net_bestval.ckpt"))
        assert all(torch.equal(v, fresh.state_dict()[k]) for k, v in bv["model_state_dict"].items())


def test_single_pass_validation_and_resume():
    with tempfile.TemporaryDirectory() as d:
        net = make_net()
        run(net, d, num_epochs=1, val_mode="single_pass")
        run(net, d, num_epochs=2, start_epoch=1, val_mode="single_pass",
            ckpt=os.path.join(d, "net.ckpt"))


def test_single_pass_at_the_top_step():
    """val_step=-1: every val slice is evaluated at the top training step -- std_fwd the
    bridge's last, x_t = mu_x1 x1 + mu_x0 x0 + std_sb noise with mu_x1 = 0.999 on the 1000-step
    grid, so in effect the net's one-shot E[x0 | x1]. Training steps stay random."""
    import training.i2sb_recon as tir
    from sb.base import bridge_coeffs
    sched = build_schedule(kind="brownian", tau=TAU, n_points=N)
    seen, real = [], tir.predict_x0_recon

    def spy(net, x_t, std_fwd, **kw):
        if not net.training:
            seen.append((x_t.clone(), kw["x1"].clone(), std_fwd.flatten().clone()))
        return real(net, x_t, std_fwd, **kw)

    tir.predict_x0_recon = spy
    try:
        with tempfile.TemporaryDirectory() as d:
            run(make_net(), d, num_epochs=1, val_mode="single_pass", val_step=-1)
    finally:
        tir.predict_x0_recon = real
    assert seen, "validation never called the net"
    _, mu_x1, std_sb = bridge_coeffs(sched)
    assert float(mu_x1[-1]) > 0.998                       # the top step is (almost) all x1
    for x_t, x1, s in seen:
        assert torch.allclose(s, sched.std_fwd[-1].expand_as(s))
        rel = float((x_t - x1).norm() / x1.norm())         # 0.1% of x0 - x1, plus std_sb noise
        assert rel < 0.1, rel
    with tempfile.TemporaryDirectory() as d:
        raises(ValueError, lambda: run(make_net(), d, val_mode="full_recon", val_step=-1),
               "single_pass setting")


def test_single_pass_validation_runs_without_autograd():
    """The one-step validation path (predict_x0_recon) builds no graph: with autograd on, an
    sbunet's attention activations piled up across val batches and ran an 80 GB GPU out of
    memory at the first validation (2026-11-20). Training steps keep autograd."""
    import training.i2sb_recon as tir
    grad_on, real = [], tir.predict_x0_recon

    def spy(net, x_t, std_fwd, **kw):
        out = real(net, x_t, std_fwd, **kw)
        grad_on.append((net.training, torch.is_grad_enabled(), out.requires_grad))
        return out

    tir.predict_x0_recon = spy
    try:
        with tempfile.TemporaryDirectory() as d:
            run(make_net(), d, num_epochs=1, val_mode="single_pass")
    finally:
        tir.predict_x0_recon = real
    val = [g for g in grad_on if not g[0]]
    assert val, "validation never called the net"
    assert not any(enabled or req for _, enabled, req in val), val
    assert any(enabled for training, enabled, _ in grad_on if training)   # training: autograd


def test_sbunet_inv_x1_is_the_stable_baseline_plus_the_guide_channel():
    """sbunet_inv_x1 = sbunet_inv_stable (553M ADM, its whole stable recipe) with cond_x1 on: the
    regressor also sees x1, which for these cells IS the guide (x1_source 'guide')."""
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import make_guided_recon_configs as g
    a, b = g.MODELS["sbunet_inv_stable"], g.MODELS["sbunet_inv_x1"]
    assert b["x1_source"] == "guide"
    assert {k: v for k, v in b.items() if k != "model"} == {k: v for k, v in a.items()
                                                             if k != "model"}
    pa, pb = a["model"]["params"], b["model"]["params"]
    assert pa["cond_x1"] is False and pb["cond_x1"] is True
    assert {k: v for k, v in pb.items() if k != "cond_x1"} == \
        {k: v for k, v in pa.items() if k != "cond_x1"}


def test_refuses_schedule_mismatch_and_embedding():
    with tempfile.TemporaryDirectory() as d:
        raises(ValueError, lambda: run(make_net(tau=0.2), d), "schedule mismatch")
        net = make_net()
        net.pad_stride = 64                                  # pretend it needs a bigger grid
        raises(ValueError, lambda: run(net, d), "pad_stride")


def test_bridge_target_follows_the_operator_maps():
    """Online maps in a different phase convention: x0 must be the image THEY produce from the
    full k-space, gt the stored image, and |x0| == |gt| (the metrics are unchanged)."""
    import training.i2sb_recon as tir
    from operators.fourier import fftc
    kspace, smaps, image, mask, pad_hw = phantom(2)
    kspace = fftc(smaps * image)                                     # consistent full k-space
    yy = torch.linspace(-2, 2, H)
    phase = torch.exp(1j * (yy[:, None] + 0.5 * yy[None, :])).to(torch.complex64)
    online = smaps * phase                                           # same maps, other reference

    real = tir.prepare_measurement
    def fake(**kw):
        y, s, extra = real(**{**kw, "kspace_type": "simulated", "online_smaps": None})
        return y, s, {**extra, "smaps": online, "smaps_data": smaps}
    tir.prepare_measurement = fake
    try:
        meas = dict(R=4, acs_lines=4, mask_dist="uniform", mask_offset=0, center_frac=None,
                    adjust_accel=False, noise_dist="uniform", online_smaps="espirit",
                    online_smaps_kws=None, x1_source="adjoint")
        batch = (kspace, smaps, image, mask, pad_hw)
        net = make_net()
        x0, x1, y, E, s, om, gt, guide = tir._measure(batch, net, "cpu",
                                                      kspace_type="measurement_awgn",
                                                      noise_std=0.0, x0_source="operator", **meas)
        assert guide is None                                          # 5-tuple batch: no side
        assert torch.allclose(gt, image)
        assert torch.allclose(x0, image * phase.conj(), atol=1e-5)
        assert torch.allclose(x0.abs(), gt.abs(), atol=1e-5)
        x0s = tir._measure(batch, net, "cpu", kspace_type="measurement_awgn", noise_std=0.0,
                           x0_source="stored", **meas)[0]
        assert torch.allclose(x0s, image)
        x0sim = tir._measure(batch, net, "cpu", kspace_type="simulated", noise_std=0.0,
                             x0_source="operator", **meas)[0]
        assert torch.allclose(x0sim, image)                          # simulated: image IS x0
    finally:
        tir.prepare_measurement = real


def test_shipped_configs_reach_the_loop_and_build():
    from models import build_model
    params = inspect.signature(train_i2sb_recon).parameters
    for anat in ("brain", "knee"):
        path = os.path.join(REPO, "config", anat, "i2sb", "unet_R8.json")
        import yaml
        with open(path) as f:
            cfg = yaml.safe_load(f)                 # how train.py reads it: 1e-06 is a STRING
        assert isinstance(cfg["scheduler"]["params"]["eta_min"], float),             f"{anat}: eta_min loads as {cfg['scheduler']['params']['eta_min']!r}"
        assert cfg["task"] == "i2sb_recon"
        blocks = [cfg["training"], cfg["mri"], cfg["i2sb"], cfg["paths"]]
        seen = set()
        for b in blocks:
            for k in b:
                assert k in params, f"{anat}: {k!r} is not a train_i2sb_recon argument"
                assert k not in seen, f"{anat}: {k!r} appears in two config blocks"
                seen.add(k)
        for k in ("kind", "tau", "n_points", "beta_max"):
            assert cfg["model"]["params"][k] == cfg["i2sb"][k], (anat, k)
        net = build_model(cfg)
        assert isinstance(net, SBReconUnet)
        net.assert_schedule_matches(build_schedule(
            **{k: cfg["i2sb"][k] for k in ("kind", "tau", "n_points", "beta_max")}))


def _rel_res(x, y, E):
    return float((y - E(x)).abs().pow(2).sum().sqrt() / y.abs().pow(2).sum().sqrt())


def test_cg_data_consistency_solves_the_tikhonov_problem():
    """x_bar = argmin ||y - E x||^2 + lam ||x - x_hat||^2: the normal equations hold, 0 iters is
    the identity, and a hallucinating x_hat is pulled toward the data."""
    _, smaps, image, _, _ = phantom(2)
    E = operator(smaps, image)
    y = E(image)
    g = torch.Generator().manual_seed(1)
    x_hat = image + 0.3 * torch.randn(image.shape, generator=g, dtype=torch.complex64)
    assert cg_data_consistency(x_hat, y, E, 1e-2, 0) is x_hat
    lam = 1e-2
    x = cg_data_consistency(x_hat, y, E, lam, 200)
    normal = E.adjoint(E(x) - y) + lam * (x - x_hat)
    assert float(normal.abs().max()) < 1e-4, float(normal.abs().max())
    assert _rel_res(x, y, E) < 0.1 * _rel_res(x_hat, y, E)
    # few iterations from the warm start already cut the data residual, per slice
    x7 = cg_data_consistency(x_hat, y, E, 7e-5, 7)
    for b in range(2):
        Eb = _slice_op(smaps, image, b)
        assert _rel_res(x7[b:b + 1], y[b:b + 1], Eb) < 0.5 * _rel_res(x_hat[b:b + 1],
                                                                      y[b:b + 1], Eb)


def _slice_op(smaps, image, b):
    return operator(smaps[b:b + 1], image[b:b + 1])


def test_dc_sampler_corrects_a_hallucinating_regressor():
    """A regressor that adds a structure the data rules out: the plain sampler keeps it, the
    CG-corrected sampler (I2SB-Recon) removes most of it. dc_iters=0 is the plain sampler."""
    _, smaps, image, _, _ = phantom(2)
    E = operator(smaps, image)
    y = E(image)
    sched = build_schedule(kind="brownian", tau=TAU, n_points=N)
    blob = torch.zeros_like(image)
    blob[..., 10:14, 10:14] = 0.5

    def hallucinator(x_t, sigma=None, **_):
        return image + blob, None

    out = {}
    for it in (0, 7):
        torch.manual_seed(0)
        out[it] = i2sb_recon_sample(hallucinator, y, E, sched, nfe=10, verbose=False,
                                    dc_iters=it, dc_lam=7e-5)[0]
    torch.manual_seed(0)
    plain = i2sb_recon_sample(hallucinator, y, E, sched, nfe=10, verbose=False)[0]
    assert torch.equal(plain, out[0])
    err = {k: float((v - image).abs().pow(2).sum().sqrt()) for k, v in out.items()}
    assert err[7] < 0.5 * err[0], err
    assert _rel_res(out[7], y, E) < 0.5 * _rel_res(out[0], y, E)


def test_eps_parameterization_and_loss():
    """predict="eps": the UNet's output is the bridge noise and the net returns
    x0_hat = x_t - std_fwd * eps_hat (I2SB runner.py compute_pred_x0); loss_target="eps" trains
    it with the eps-matching MSE, and refuses an extra t-weighting on top."""
    torch.manual_seed(0)
    net = SBReconUnet(cond_x1=False, predict="eps", model_channels=32, num_res_blocks=1,
                      channel_mult=(1, 2), attention_resolutions=(16,), image_size=H,
                      num_head_channels=32, kind="brownian", tau=TAU, n_points=N)
    x = torch.randn(2, 1, H, H, dtype=torch.complex64)
    sigma = torch.tensor([0.05, 0.2]).view(2, 1, 1, 1)
    eps = torch.randn(2, 2, H, H)
    net.unet.forward = lambda inp, sigma=None, step=None: (eps, None)
    out, _ = net(x, sigma=sigma)
    assert torch.allclose(out, x - sigma * from_planar(eps), atol=1e-6)
    raises(ValueError, lambda: SBReconUnet(predict="v"), "predict")
    with tempfile.TemporaryDirectory() as d:
        torch.manual_seed(0)
        net = SBReconUnet(cond_x1=False, predict="eps", model_channels=32, num_res_blocks=1,
                          channel_mult=(1, 2), attention_resolutions=(16,), image_size=H,
                          num_head_channels=32, kind="brownian", tau=TAU, n_points=N)
        before = [p.detach().clone() for p in net.parameters()]
        run(net, d, num_epochs=1, loss_target="eps", ema_decay=0.99, accum_steps=2)
        assert any(not torch.equal(a, b) for a, b in zip(before, net.parameters()))
        assert all(torch.isfinite(p).all() for p in net.parameters())
        raises(ValueError, lambda: run(net, d, num_epochs=1, loss_target="eps",
                                       loss_weight="snr"), "loss_target")
        raises(ValueError, lambda: run(net, d, num_epochs=1, loss_target="x1"), "loss_target")


def test_bridge_inversion_is_their_update():
    """sb/i2sb_recon.py::bridge_inversion is I2SB-Inversion's ddim_inversion loop step for step:
    x_{i+1} = x_i - (s_{i+1}^2 - s_i^2) / (s_i^2 + 1e-8) * (x_i - x0_hat(x_i, i)), indices
    0..n-1, their code's sign; and the full method returns the data-consistent target for an
    oracle regressor."""
    from sb.i2sb_recon import bridge_inversion, i2sb_inversion_sample
    sched = build_schedule(kind="brownian", tau=TAU, n_points=N)
    x = torch.randn(1, 1, 8, 8, dtype=torch.complex64)

    def half(x_t, sigma=None, **_):
        return 0.5 * x_t, None
    n = 50
    got = bridge_inversion(half, x, sched, n_steps_inv=n)
    s2 = sched.std_fwd.double() ** 2
    want = x.clone()
    for i in range(n - 1):
        c = float((s2[i + 1] - s2[i]) / (s2[i] + 1e-8))
        want = want - c * (want - 0.5 * want)
    assert torch.allclose(got, want, rtol=1e-4, atol=1e-6)

    _, smaps, image, _, _ = phantom(2)
    E = operator(smaps, image)
    y = E(image)

    def oracle(x_t, sigma=None, **_):
        return image, None
    torch.manual_seed(0)
    rec, extra = i2sb_inversion_sample(oracle, y, E, sched, x1=E.adjoint(y), nfe=10)
    assert set(extra) == {"recon_1", "b_hat"}
    for v in (rec, extra["recon_1"], extra["b_hat"]):
        assert float((v - image).abs().max() / image.abs().max()) < 0.05


def test_debiased_ascent_is_i2sb_iterate_for_iterate():
    """The ImMAP ascent run in u = x0 + sigma eps, with I2SB's step size (h = 1 - r^2) and the
    same noise draws, IS I2SB: every iterate maps to reverse_sample's bridge state through
    x = (1 - m) u + m x1, and the final recons agree -- with and without the CG data step, for a
    real (random-init) UNet and per-sample noise scales."""
    from sb.i2sb_recon import debiased_ascent
    _, smaps, image, _, _ = phantom(2)
    E = operator(smaps, image)
    y = E(image)
    x1 = E.adjoint(y)
    sched = build_schedule(kind="brownian", tau=TAU, n_points=N)
    net = make_net().eval()
    with torch.no_grad():                    # the ADM output layer starts at zero: make D non-trivial
        g = torch.Generator().manual_seed(0)
        for p in net.parameters():
            p.add_(0.05 * torch.randn(p.shape, generator=g))
    nfe = 8
    for dc in (0, 7):
        for kappa in (None, torch.tensor([1.0, 0.5])):
            torch.manual_seed(3)
            ref, xs, _ = reverse_sample_ref(net, y, E, sched, x1, nfe, dc, kappa)
            torch.manual_seed(3)
            trace = []
            x, v = debiased_ascent(net, x1, sched, y=y, E=E, nfe=nfe, dc_iters=dc,
                                   noise_scale=kappa, trace=trace)
            scale = float(ref.abs().max())
            assert scale > 0.1, scale                                  # a non-trivial recon
            assert float((x - ref).abs().max()) < 1e-4 * scale, (dc, kappa)
            # iterate for iterate: reverse_sample logs newest-first
            ours = [t["x"] for t in trace]
            theirs = list(torch.flip(xs, dims=(1,)).unbind(1))
            assert len(ours) == len(theirs) == nfe
            for a, b in zip(ours, theirs):
                assert float((a - b).abs().max()) < 1e-4 * scale


def reverse_sample_ref(net, y, E, sched, x1, nfe, dc, kappa):
    """i2sb_recon_sample with every iterate logged."""
    from sb.base import reverse_sample, forward_std as fstd
    from sb.i2sb_recon import predict_x0_recon

    def pred(x_t, step):
        st = torch.full((x_t.shape[0],), step, dtype=torch.long)
        x0 = predict_x0_recon(net, x_t, fstd(sched, st, xdim=x_t.shape[1:]), x1=x1, y=y, E=E)
        return cg_data_consistency(x0, y, E, 7e-5, dc)
    return reverse_sample(sched, pred, x1, nfe=nfe, log_count=nfe, verbose=False,
                          noise_scale=kappa)


def test_debiased_ascent_from_noise_and_step_sizes():
    """Started from PURE NOISE at a finite level, the same ascent recovers the target (oracle
    regressor); h = "ode" injects nothing, so from the bridge start it is deterministic; a step
    size below 1 - r is refused (the injection would need negative variance)."""
    from sb.i2sb_recon import debiased_ascent
    _, smaps, image, _, _ = phantom(2)
    E = operator(smaps, image)
    y = E(image)
    x1 = E.adjoint(y)
    sched = build_schedule(kind="brownian", tau=TAU, n_points=N)

    def oracle(x_t, sigma=None, **_):
        return image, None
    for h in ("i2sb", "ode", 1.0):
        torch.manual_seed(0)
        x, v = debiased_ascent(oracle, x1, sched, nfe=10, h=h, start="noise", start_step=700)
        assert float((v - image).abs().max()) < 1e-6
        assert float((x - image).abs().max() / image.abs().max()) < 0.05, h

    def shrink(x_t, sigma=None, **_):                       # a smooth, non-oracle regressor
        return 0.5 * x_t + 0.1, None
    outs = []
    for seed in (0, 1):
        torch.manual_seed(seed)
        outs.append(debiased_ascent(shrink, x1, sched, nfe=10, h="ode")[0])
    assert torch.equal(outs[0], outs[1])                    # no injected noise anywhere
    raises(ValueError, lambda: debiased_ascent(shrink, x1, sched, nfe=10, h=0.01), "outside")
    raises(ValueError, lambda: debiased_ascent(shrink, x1, sched, start="noise"), "start_step")


def test_support_and_trace():
    """`support`: every x0 prediction (so the recon) is 0 outside it, also with CG; with
    `support_state` the state is too. `trace`: one entry per evaluation, pre / post DC."""
    _, smaps, image, _, _ = phantom(2)
    E = operator(smaps, image)
    y = E(image)
    sched = build_schedule(kind="brownian", tau=TAU, n_points=N)
    bg = torch.zeros_like(image)
    bg[..., :4, :] = 0.3                                     # the regressor leaks background
    sup = torch.ones(2, 1, H, H, dtype=torch.bool)
    sup[..., :6, :] = False

    def leaky(x_t, sigma=None, **_):
        return image + bg, None

    for dc in (0, 3):
        trace = []
        torch.manual_seed(0)
        rec = i2sb_recon_sample(leaky, y, E, sched, nfe=6, verbose=False, dc_iters=dc,
                                dc_lam=1e-2, support=sup, trace=trace)[0]
        assert float(rec[~sup.expand_as(rec)].abs().max()) == 0.0
        assert len(trace) == 6 and all(set(t) == {"step", "x_t", "x0_pre", "x0_dc", "x0_post"}
                                       for t in trace)
        assert float(trace[0]["x0_pre"][..., :4, :].abs().max()) > 0.1   # before the support
        assert float(trace[0]["x0_post"][..., :4, :].abs().max()) == 0.0
        # the state keeps its background unless support_state
        assert float(trace[-1]["x_t"][..., :4, :].abs().max()) > 0
    trace = []
    i2sb_recon_sample(leaky, y, E, sched, nfe=6, verbose=False, support=sup, support_state=True,
                      trace=trace)
    assert all(float(t["x_t"][..., :6, :].abs().max()) == 0.0 for t in trace)


def test_online_support_thresholds_the_operators_eigenvalues():
    import physics.online_smaps as osm
    from sb.i2sb_recon import online_support
    lam = torch.linspace(0, 1, H * H).reshape(1, H, H).expand(2, H, H)
    seen = {}

    def fake(y, mask, acs_lines=None, thresh_eig=None, return_lam=False, **kw):
        seen.update(kw, thresh_eig=thresh_eig, return_lam=return_lam)
        return torch.ones(2, 4, H, H, dtype=torch.complex64), lam
    real, osm.online_smaps = osm.online_smaps, fake
    try:
        s = online_support(torch.zeros(2, 4, H, H, dtype=torch.complex64), None, 4, 0.9,
                           kernel_size=4, thresh_eig=0.0)
    finally:
        osm.online_smaps = real
    assert s.shape == (2, 1, H, H) and s.dtype == torch.bool
    assert torch.equal(s[:, 0], lam > 0.9)
    assert seen["return_lam"] and seen["thresh_eig"] == 0.0 and seen["kernel_size"] == 4


def test_dc_validation_logs_both_samplers():
    with tempfile.TemporaryDirectory() as d:
        wb = FakeWandb()
        run(make_net(), d, num_epochs=1, wandb=wb, dc_iters=3, dc_lam=1e-3)
        keys = wb.keys()
        for k in ("val/psnr", "val/nodc_psnr", "val/nodc_ssim", "val/nodc_nrmse"):
            assert k in keys, (k, sorted(keys))
        raises(ValueError, lambda: run(make_net(), d, dc_iters=-1), "dc_iters")
    with tempfile.TemporaryDirectory() as d:
        wb = FakeWandb()
        run(make_net(), d, num_epochs=1, wandb=wb)
        assert "val/nodc_psnr" not in wb.keys()


def test_acs_bridge_start_is_the_centre_block_low_pass():
    """x1_source="acs": E^H of y restricted to the contiguous sampled block around the centre
    line -- exactly the coil-combined low-pass of the full k-space there, so no aliasing."""
    from operators.fourier import ifftc as _ifftc
    _, smaps, image, _, _ = phantom(2)
    E = operator(smaps, image)
    y = E(image)
    acs = acs_lines_mask(y, E)
    lines = acs.reshape(-1, H)[0]
    idx = torch.nonzero(lines).flatten()
    assert bool(lines[H // 2]) and int(idx[-1] - idx[0] + 1) == int(lines.sum())   # contiguous
    sampled = (E.ops[0].mask.abs() > 0).reshape(-1, H).any(0) if torch.is_tensor(
        E.ops[0].mask) else None
    if sampled is not None:
        assert int(lines.sum()) < int(sampled.sum())                      # outer lines dropped
        assert not bool(sampled[idx[0] - 1]) and not bool(sampled[idx[-1] + 1])  # maximal run
    x1 = bridge_start(y, E, "acs")
    full = Sense(smaps).forward(image)                                    # coil images
    k = __import__("operators.fourier", fromlist=["fftc"]).fftc(full) * lines.view(1, 1, 1, H)
    want = (smaps.conj() * _ifftc(k)).sum(1, keepdim=True)
    assert torch.allclose(x1, want, atol=1e-5), float((x1 - want).abs().max())
    # same from y's support alone (no Mask op to read)
    class Bare:
        pass
    from_y = acs_lines_mask(y, Bare()).reshape(-1, H)                     # one row per slice
    assert from_y.shape[0] == 2 and all(torch.equal(r, lines) for r in from_y)
    raises(ValueError, lambda: acs_lines_mask(y * 0, Bare()), "centre line")


def test_training_with_acs_bridge_start():
    with tempfile.TemporaryDirectory() as d:
        wb = FakeWandb()
        run(make_net(), d, num_epochs=1, wandb=wb, x1_source="acs")
        assert "val/psnr" in wb.keys()


def test_crop_to_batch():
    """CROP TO BATCH: slices measured on their own grids, cropped and stacked; image-domain nets
    only; kappa from the FULL x1; validation still on the full grid."""
    from training.i2sb_recon import _crop_stack
    # the stack: 2 parts of batch 2 -> one batch of 4, every image-domain tensor cropped
    parts = []
    for s in range(2):
        x0 = torch.randn(2, 1, H, H, dtype=torch.complex64)
        x1 = torch.randn(2, 1, H, H, dtype=torch.complex64)
        x1[..., :4, :] *= 10                                   # rows the crop removes
        parts.append((x0, x1, "y", "E", torch.full((2,), 0.01 * (s + 1)),
                      torch.ones(2, 1, H, H, dtype=torch.bool), x0.abs(), None))
    kfn = lambda v: v.abs().flatten(1).mean(1)                 # noqa: E731
    x0, x1, y, E, sn, org, gt, guide, kappa, dc = _crop_stack(parts, (24, 20), kfn)
    assert x0.shape == x1.shape == org.shape == gt.shape == (4, 1, 24, 20)
    assert y is None and E is None and guide is None and sn.shape == (4,)
    # each slice's own measurement and UNCROPPED x0, for the training-time CG step
    assert [d[:2] for d in dc] == [("y", "E")] * 2
    assert all(d[2] is p[0] for d, p in zip(dc, parts))
    full = torch.cat([kfn(p[1]) for p in parts])
    assert torch.allclose(kappa, full), "kappa must come from the uncropped x1"
    assert torch.equal(x0[2:], parts[1][0][..., 4:28, 6:26])   # the centre crop, in order
    # the loop: trains on stacked crops, validates on the full grid
    with tempfile.TemporaryDirectory() as d:
        net = make_net()
        before = [p.detach().clone() for p in net.parameters()]
        wb = FakeWandb()
        run(net, d, num_epochs=1, wandb=wb, crop=(24, 24), crop_batch=2, val_mode="single_pass")
        assert any(not torch.equal(a, b) for a, b in zip(before, net.parameters()))
        assert "val/psnr" in wb.keys()
    # guard rails
    with tempfile.TemporaryDirectory() as d:
        raises(ValueError, lambda: run(make_net(), d, num_epochs=1, crop_batch=2), "set crop")
        net = make_net()
        net.image_domain_only = False
        raises(ValueError, lambda: run(net, d, num_epochs=1, crop=(24, 24)), "image-domain")


def test_warmup_cosine_schedule():
    """Scheduler "WarmupCosine": linear warmup to the base LR, cosine to eta_min, and a backtrack
    rescale (training/common.py::rescale_schedule) only scales its amplitude."""
    from training.common import rescale_schedule, warmup_cosine
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=1e-3)
    sch = warmup_cosine(opt, warmup_steps=10, T_max=110, eta_min=1e-5)
    lrs = []
    for _ in range(130):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sch.step()
    assert abs(lrs[0] - 1e-4) < 1e-12 and abs(lrs[9] - 1e-3) < 1e-12        # (k+1)/10 of base
    assert all(a <= b + 1e-15 for a, b in zip(lrs[:10], lrs[1:10]))          # rising warmup
    assert abs(lrs[60] - (1e-5 + (1e-3 - 1e-5) * 0.5)) < 1e-9                # cosine midpoint
    assert all(abs(v - 1e-5) < 1e-12 for v in lrs[110:])                     # held at eta_min
    new = rescale_schedule(opt, sch, [5e-4])
    assert abs(new[0] - 0.5 * opt.param_groups[0]["lr"] / 0.5) < 1e-12
    raises(ValueError, lambda: warmup_cosine(opt, warmup_steps=0, T_max=10), "warmup_steps")


def test_grad_stats_and_dead_grad_alarm():
    """train/grad_norm (pre-clip) and train/zero_grad_frac are logged; dead_grad_alarm stops a run
    whose trunk is cut off from the loss (here: the final GroupNorm's output detached, as an
    overflowed GroupNorm does to sbunet_inv), and lets a healthy one through."""
    alarm = dict(val_mode="single_pass", dead_grad_alarm=0.5, dead_grad_after=4)
    with tempfile.TemporaryDirectory() as d:
        wb = FakeWandb()
        run(make_net(), d, num_epochs=3, wandb=wb, clip_grad=1.0, **alarm)    # healthy: no alarm
        logs = [c[1] for c in wb.calls if "train/grad_norm" in c[1]]
        assert len(logs) == 3 and all(g["train/grad_norm"] > 0 for g in logs)
        # ADM's zero-initialized branch outputs: most tensors start at exactly zero gradient
        # (hence dead_grad_after), and wake up within the first steps
        assert logs[0]["train/zero_grad_frac"] > 0.5 > logs[-1]["train/zero_grad_frac"], logs
    with tempfile.TemporaryDirectory() as d:
        net = make_net()
        net.unet.out[0].register_forward_hook(lambda m, i, o: o.detach())
        raises(RuntimeError, lambda: run(net, d, num_epochs=3, **alarm), "EXACTLY zero gradient")
        raises(ValueError, lambda: run(make_net(), d, num_epochs=1, dead_grad_alarm=2.0),
               "fraction")


def test_sb_recon_cdl_adapter_and_training():
    """SBReconCDL: SBCDLNet on complex [x_t, x1] behind the recon interface; trains cropped to
    batch, calls project(), refuses what it cannot use."""
    from models.sb_recon_cdl import SBReconCDL
    torch.manual_seed(0)
    net = SBReconCDL(K=2, M=8, P=3, s=2, deg_eta=0, deg_tau=1, kind="brownian", tau=TAU,
                     n_points=N)
    assert net.image_domain_only and net.cond_x1
    sched = build_schedule(kind="brownian", tau=TAU, n_points=N)
    x = torch.randn(2, 1, H, H, dtype=torch.complex64)
    out, _ = net(x, sigma=sched.std_fwd[[3, 500]].view(-1, 1, 1, 1), x1=x)
    assert out.shape == x.shape and out.is_complex()
    raises(ValueError, lambda: net(x, sigma=sched.std_fwd[:2]), "needs x1")
    raises(ValueError, lambda: net(x, sigma=sched.std_fwd[:2], x1=x, guide=x), "unguided")
    raises(TypeError, lambda: net(x.real, sigma=sched.std_fwd[:2], x1=x), "complex")
    raises(ValueError, lambda: SBReconCDL(complex=False), "sets SBCDLNet's")
    with tempfile.TemporaryDirectory() as d:
        before = [p.detach().clone() for p in net.parameters()]
        wb = FakeWandb()
        run(net, d, num_epochs=1, wandb=wb, crop=(24, 24), crop_batch=2,
            val_mode="single_pass", dead_grad_alarm=0.5)
        assert any(not torch.equal(a, b) for a, b in zip(before, net.parameters()))
        assert "val/psnr" in wb.keys()


def paired_phantom(n, seed=0, psi=None):
    """Paired slices (kspace, smaps, image, organ, pad_hw, side) with KNOWN smooth coil maps, two
    objects with different smooth phases, and offline maps carrying an arbitrary per-pixel
    convention e^{-i psi}: what the paired knee loader serves with target 'sense'."""
    from operators.fourier import fftc, ifftc
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, H), indexing="ij")
    ang = torch.linspace(0, 2 * np.pi, NC + 1)[:-1]
    S = torch.stack([torch.exp(-((yy - 0.8 * torch.sin(a)) ** 2 + (xx - 0.8 * torch.cos(a)) ** 2))
                     * torch.exp(1j * (0.9 * torch.sin(a) * xx + 0.6 * torch.cos(a) * yy))
                     for a in ang])
    S = (S / S.abs().pow(2).sum(0, keepdim=True).sqrt()).to(torch.complex64)
    disk = ((yy ** 2 + xx ** 2) < 0.7).float()
    out = []
    for i in range(n):
        p = (torch.rand(5, generator=g) - 0.5).tolist()
        mag = disk * (0.5 + 0.4 * torch.sin((3 + 2 * p[0]) * yy) * torch.cos(4 * xx))
        fs = (mag * torch.exp(1j * (2 * p[1] + p[2] * xx + 0.5 * yy))).to(torch.complex64)
        pd = (1.8 * mag * torch.exp(1j * (2 * p[3] + p[4] * yy - 0.7 * xx))).to(torch.complex64)
        ps = torch.full((H, H), 0.0) if psi is None else psi
        S_off = S * torch.exp(-1j * ps).to(torch.complex64)                 # ESPIRiT's convention
        k, side = fftc(S * fs), fftc(S * pd)
        image = (S_off.conj() * ifftc(k)).sum(0, keepdim=True)
        out.append((k, S_off, image, torch.ones(1, H, H, dtype=torch.bool), torch.tensor([H, H]),
                    side))
    return [torch.stack(v) for v in zip(*out)], S


def test_offline_pairs_are_phase_corrected_and_convention_free():
    """OFFLINE PAIRS: x = x_raw conj(sgn(x_low)) per scan; independent of the maps' phase
    convention; the same image the phase-corrected ONLINE operator combines; and the two scans
    come out aligned."""
    from operators.fourier import ifftc
    from physics.online_smaps import center_mask, phase_correct_maps
    from training.i2sb_recon import _offline_pair
    kw = dict(acs_lines=8, center_frac=None)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, H), indexing="ij")
    (b0, S), (b1, _) = paired_phantom(2), paired_phantom(2, psi=2.5 * xx * yy + 1.0)
    x0, x1, y, E, sn, org, gt, guide = _offline_pair(b0, "cpu", **kw)
    assert x0.shape == x1.shape == (2, 1, H, H) and y is None and E is None and guide is None
    # (1) the formula, computed independently
    cm = center_mask(b0[0], 8)
    raw = (b0[1].conj() * ifftc(b0[0])).sum(1, keepdim=True)
    low = (b0[1].conj() * ifftc(b0[0] * cm)).sum(1, keepdim=True)
    ref = raw * torch.where(low.abs() > 0, low.conj() / low.abs().clamp_min(1e-30),
                            torch.ones_like(low))
    assert torch.allclose(x0, ref, atol=1e-5)
    # (2) another ESPIRiT convention psi on the maps: the SAME pair
    y0, y1 = _offline_pair(b1, "cpu", **kw)[:2]
    assert torch.allclose(x0, y0, atol=1e-4) and torch.allclose(x1, y1, atol=1e-4)
    # (3) what the phase-corrected online operator combines (its own convention, calibrated on
    # the masked measurement's centre block) is the same target image
    mask = torch.zeros(1, 1, 1, H)
    mask[..., ::4] = 1
    mask[..., H // 2 - 4:H // 2 + 4] = 1
    S_on = S * torch.exp(-1j * (1.3 * yy - 0.4)).to(torch.complex64)
    Sp = phase_correct_maps(S_on.expand_as(b0[1]), ifftc(mask * b0[0] * cm))
    x0_online = Sense(Sp).adjoint(ifftc(b0[0]))
    assert torch.allclose(x0, x0_online, atol=1e-4)
    # (4) the two scans: their phase difference on the object shrinks
    sup = (gt.abs() > 0.2 * gt.abs().max())

    def rms_phase(a, b):
        c = (a * b.conj())[sup]
        return float((c.abs() * torch.angle(c) ** 2).sum() / c.abs().sum()) ** 0.5
    raw1 = (b0[1].conj() * ifftc(b0[5])).sum(1, keepdim=True)
    assert rms_phase(x1, x0) < 0.3 * rms_phase(raw1, raw), (rms_phase(x1, x0), rms_phase(raw1, raw))
    assert torch.allclose(x0.abs(), raw.abs(), atol=1e-5)                 # magnitudes untouched


def test_measured_pair_matches_the_offline_training_pair():
    """At validation and sampling (`_measure`: online ESPIRiT on y, phase_correct, the guide on the
    operator's maps) the bridge pair is the training pair's: the guide is rotated by ITS OWN
    centre-block phase, not by the target's (which the operator's maps carry)."""
    from operators.fourier import ifftc
    from training.i2sb_recon import _measure, _offline_pair
    (b, _) = paired_phantom(1)
    meas = dict(R=4, acs_lines=8, mask_dist="uniform", mask_offset=0, center_frac=None,
                adjust_accel=False, noise_dist="uniform", online_smaps="espirit",
                online_smaps_kws={"phase_correct": True, "thresh_eig": 0.0, "kernel_size": 4},
                x1_source="guide", x0_source="operator", guide_R=1, guide_acs_lines=0,
                guide_mask_dist="uniform", guide_maps="operator")
    x0m, x1m, _, E, *_ = _measure(b, make_net(), "cpu", kspace_type="measurement_awgn",
                                  noise_std=0.0, guide_offset=0, **meas)
    x0o, x1o = _offline_pair(b, "cpu", acs_lines=8, center_frac=None)[:2]
    sup = (x0o.abs() > 0.2 * x0o.abs().max())

    def rms_deg(a, c):
        z = (a * c.conj())[sup]
        return float(torch.rad2deg(((z.abs() * torch.angle(z) ** 2).sum() / z.abs().sum()).sqrt()))
    old_guide = Sense(next(o.smaps for o in E.ops if hasattr(o, "smaps"))).adjoint(ifftc(b[5]))
    assert rms_deg(x0m, x0o) < 3.0, rms_deg(x0m, x0o)            # the target: same convention
    assert rms_deg(x1m, x1o) < 3.0, rms_deg(x1m, x1o)            # the guide: its OWN low-res phase
    assert rms_deg(old_guide, x1o) > 5 * max(rms_deg(x1m, x1o), 1.0), \
        (rms_deg(old_guide, x1o), rms_deg(x1m, x1o))             # the target's rotation was not


def test_training_on_offline_pairs():
    """The loop trains on offline pairs (full grid and cropped to batch), no measurement, and
    refuses the setups the pairs do not fit."""
    (b, _) = paired_phantom(4)
    dl = DataLoader(TensorDataset(*b), batch_size=2, shuffle=False)
    base = dict(num_epochs=1, steps_per_epoch=2, val_every_epochs=1, kind="brownian", tau=TAU,
                n_points=N, R=4, acs_lines=8, kspace_type="measurement_awgn",
                online_smaps="espirit", online_smaps_kws={"phase_correct": True},
                x1_source="guide", guide_maps="operator", train_pairs="offline")

    def go(net, d, **kw):
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        return train_i2sb_recon(net, opt, None, "cpu", dl, None, save_dir=d, **dict(base, **kw))
    for extra in ({}, dict(crop=(24, 24), crop_batch=2)):
        with tempfile.TemporaryDirectory() as d:
            net = make_net(cond_x1=True)
            before = [p.detach().clone() for p in net.parameters()]
            go(net, d, **extra)
            assert any(not torch.equal(a, c) for a, c in zip(before, net.parameters())), extra
    with tempfile.TemporaryDirectory() as d:
        raises(ValueError, lambda: go(make_net(), d, x1_source="acs"), "x1_source 'guide'")
        raises(ValueError, lambda: go(make_net(), d, online_smaps_kws={}), "phase-corrected")
        # a net that reads (y, E) trains on offline pairs too (they carry a measurement for it,
        # test_bridge_tgvn_...); an image-domain net that takes a guide IMAGE is still refused
        net = make_net()
        net.guided = True
        raises(ValueError, lambda: go(net, d), "takes a guide image")
        raises(ValueError, lambda: go(make_net(), d, train_pairs="cached"), "train_pairs")
        flat = list(b)
        flat[1] = torch.full_like(b[1], NC ** -0.5)                         # placeholder maps
        dl_flat = DataLoader(TensorDataset(*flat), batch_size=2, shuffle=False)
        raises(ValueError, lambda: train_i2sb_recon(
            make_net(), torch.optim.Adam(make_net().parameters()), None, "cpu", dl_flat, None,
            save_dir=d, **base), "placeholder")


OFF_KW = dict(acs_lines=8, center_frac=None, R=4, mask_dist="uniform", mask_offset=0,
              adjust_accel=False, noise_std=0.0, noise_dist="uniform")


def test_offline_pairs_carry_a_consistent_measurement():
    """With a mask, the offline pair carries y = M k and E = M F S_pc under the SAME phase-corrected
    maps x0 is combined with: E x0 = y exactly (the phantom is in the maps' span), the zero-filled
    start is E^H y, and the guide start is unchanged."""
    from training.i2sb_recon import _offline_pair
    (b, _) = paired_phantom(2)
    x0g, x1g, y0, E0, *_ = _offline_pair(b, "cpu", acs_lines=8, center_frac=None)
    assert y0 is None and E0 is None                                     # no mask: as before
    x0, x1, y, E, sn, *_ = _offline_pair(b, "cpu", x1_source="guide", **OFF_KW)
    assert torch.allclose(x0, x0g) and torch.allclose(x1, x1g)
    assert torch.allclose(E.forward(x0), y, atol=1e-4)
    assert float(sn.abs().max()) == 0.0
    _, x1z, yz, Ez, *_ = _offline_pair(b, "cpu", x1_source="adjoint", **OFF_KW)
    assert torch.allclose(x1z, Ez.adjoint(yz))
    raises(ValueError, lambda: _offline_pair(b, "cpu", x1_source="adjoint", acs_lines=8,
                                             center_frac=None), "need a measurement")


def test_train_dc_is_the_sampler_step_with_the_implicit_gradient():
    """_train_dc's forward is cg_data_consistency; its (implicit) gradient matches backprop
    through a converged CG; and the cropped path is the full-grid solve of the crop pasted into
    the slice's full target x0."""
    from sb.i2sb_recon import cg_data_consistency
    from solvers.cg import batched_cg
    from training.contrast_transfer import _center_crop
    from training.i2sb_recon import _offline_pair, _train_dc
    (b, _) = paired_phantom(1)
    x0, _, y, E, *_ = _offline_pair(b, "cpu", x1_source="guide", **OFF_KW)
    torch.manual_seed(0)
    pred = (x0 + 0.1 * torch.randn_like(x0)).requires_grad_()
    # a well-conditioned lam, so both solves converge in float32 (at lam 1e-2 the two gradients
    # still agree to ~0.3%, the float32 CG floor -- measured, 2026-11-25)
    lam, it = 1e-1, 60
    out = _train_dc(pred, [(y, E, x0)], None, lam, it)
    assert torch.allclose(out, cg_data_consistency(pred.detach(), y, E, lam, it), atol=1e-5)
    w = torch.randn_like(x0)
    (g_imp,) = torch.autograd.grad((out.conj() * w).real.sum(), pred)
    ref = batched_cg(lambda v: E.adjoint(E.forward(v)) + lam * v, E.adjoint(y) + lam * pred,
                     x0=pred, tol=0.0, max_iter=it, stop="rhs")
    (g_ref,) = torch.autograd.grad((ref.conj() * w).real.sum(), pred)
    rel = float((g_imp - g_ref).norm() / g_ref.norm())
    assert rel < 1e-3, rel
    # cropped: paste at the centre of the full target, solve there, crop back
    c = (16, 20)
    p_c = _center_crop(pred.detach(), c)
    full = x0.clone()
    top, left = (H - 16) // 2, (H - 20) // 2
    full[..., top:top + 16, left:left + 20] = p_c
    want = _center_crop(cg_data_consistency(full, y, E, lam, 7), c)
    got = _train_dc(p_c, [(y, E, x0)], c, lam, 7)
    assert torch.allclose(got, want, atol=1e-5)
    # the gradient reaches the crop only (x0 around it is data, not the net's)
    p_g = p_c.clone().requires_grad_()
    x0_g = x0.clone().requires_grad_()
    out = _train_dc(p_g, [(y, E, x0_g)], c, lam, 7)
    (gp, gx) = torch.autograd.grad(out.abs().pow(2).sum(), (p_g, x0_g), allow_unused=True)
    assert gp is not None and float(gp.abs().max()) > 0 and gx is None


def test_train_dc_leaves_a_perfect_crop_alone():
    """On consistent data a PERFECT crop comes back unchanged: the crop pasted into the full target
    is the full target, DC's fixed point -- as a perfect full prediction is for the sampler. The
    old zero padding (anatomy cut off by the crop set to zero) did not: y disagrees with the zeros
    and the CG step aliases that into the crop, more at a smaller lam."""
    from sb.i2sb_recon import cg_data_consistency
    from training.contrast_transfer import _center_crop
    from training.i2sb_recon import _offline_pair, _train_dc
    (b, _) = paired_phantom(1)
    x0, _, _, E, *_ = _offline_pair(b, "cpu", x1_source="guide", **OFF_KW)
    y = E.forward(x0)                                        # exactly consistent data
    c = (H - 8, H - 8)
    top, left = (H - c[0]) // 2, (H - c[1]) // 2
    assert float(x0[..., :top, :].abs().max()) > 0, "the phantom must reach past the crop"
    perfect = _center_crop(x0, c)
    rel = lambda a: float((a - perfect).norm() / perfect.norm())          # noqa: E731
    zeros = torch.zeros_like(x0)
    zeros[..., top:top + c[0], left:left + c[1]] = perfect
    for lam in (2.0, 0.1):
        got = _train_dc(perfect, [(y, E, x0)], c, lam, 7)
        assert rel(got) < 1e-4, (lam, rel(got))
        old = _center_crop(cg_data_consistency(zeros, y, E, lam, 7), c)
        assert rel(old) > 100 * max(rel(got), 1e-6), (lam, rel(old), rel(got))


def test_training_through_the_cg_step():
    """The loop trains through the CG step on offline pairs from both starts, cropped to batch and
    on the full grid, with the support-masked loss, and validates single-pass through it."""
    (b, _) = paired_phantom(4)
    dl = DataLoader(TensorDataset(*b), batch_size=1, shuffle=False)
    base = dict(num_epochs=1, steps_per_epoch=2, val_every_epochs=1, kind="brownian", tau=TAU,
                n_points=N, R=4, acs_lines=8, kspace_type="measurement_awgn",
                online_smaps="espirit", online_smaps_kws={"phase_correct": True, "kernel_size": 4},
                guide_maps="operator", train_pairs="offline", train_dc_iters=3,
                train_dc_lam=1e-2, use_organ_mask=True, val_mode="single_pass", val_step=None,
                val_seed=0, noise_std=(0.0, 0.001), val_noise_std=0.0)
    for x1s in ("guide", "adjoint"):
        for extra in ({}, dict(crop=(24, 24), crop_batch=2)):
            with tempfile.TemporaryDirectory() as d:
                net = make_net(cond_x1=True)
                before = [p.detach().clone() for p in net.parameters()]
                opt = torch.optim.Adam(net.parameters(), lr=1e-3)
                w = FakeWandb()
                train_i2sb_recon(net, opt, None, "cpu", dl,
                                 DataLoader(TensorDataset(*paired_phantom(1, seed=1)[0]),
                                            batch_size=1), save_dir=d, wandb=w,
                                 **dict(base, x1_source=x1s, **extra))
                assert any(not torch.equal(a, c) for a, c in zip(before, net.parameters())), \
                    (x1s, extra)
                psnr = [v["val/psnr"] for _, v in w.calls if "val/psnr" in v]
                assert psnr and np.isfinite(psnr[-1]), (x1s, extra)
    with tempfile.TemporaryDirectory() as d:
        raises(ValueError, lambda: train_i2sb_recon(
            make_net(), torch.optim.Adam(make_net().parameters()), None, "cpu", dl, None,
            save_dir=d, **dict(base, x1_source="guide", train_dc_lam=0.0)), "train_dc_lam > 0")


def test_sbunet_small_x1_family_configs():
    """The four cells: same net and recipe, start and training-time CG as named; with the
    support mask, the masked loss / metrics and the sampler's hard support."""
    import subprocess
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import make_guided_recon_configs as gen
    names = ("sbunet_small_x1", "sbunet_small_x1_zf", "sbunet_small_x1_cg",
             "sbunet_small_x1_zf_cg", "sbunet_small_x1_cg_lam0.1", "sbunet_small_x1_zf_cg_lam0.5",
             "sbunet_small_x1_hyb", "sbunet_small_x1_hyb_ratio", "sbunet_small_x1_hyb_cg_lam0.5")
    with tempfile.TemporaryDirectory() as out:
        subprocess.run([sys.executable, os.path.join(REPO, "scripts",
                                                     "make_guided_recon_configs.py"),
                        "--out", out, "--support-mask", "--tau", "0.19", "--models", *names],
                       check=True, cwd=REPO, stdout=subprocess.DEVNULL)
        cfgs = {}
        for n in names:
            with open(os.path.join(out, "knee", "guided", f"{n}_R8_g1_tau0.19.json")) as f:
                cfgs[n] = json.load(f)
    ref = cfgs["sbunet_small_x1"]
    for n, c in cfgs.items():
        i2 = c["i2sb"]
        assert c["model"] == ref["model"] and c["model"]["params"]["cond_x1"] is True, n
        assert c["training"]["use_organ_mask"] is True, n
        assert c["data"]["train"]["organ_mask_source"] == "smaps", n
        assert i2["support_thresh"] == gen.I2SB_SUPPORT["support_thresh"], n
        assert i2["train_pairs"] == "offline", n
        assert i2["x1_source"] == ("adjoint" if "_zf" in n else "hybrid_ratio" if "_ratio" in n
                                   else "hybrid_phase" if "_hyb" in n else "guide"), n
        cg = "_cg" in n
        assert i2.get("train_dc_iters", 0) == (gen.I2SB_DC["dc_iters"] if cg else 0), n
        if cg:
            assert i2["dc_iters"] == i2["train_dc_iters"] and i2["dc_lam"] == i2["train_dc_lam"]
            lam = float(n.split("_lam")[1]) if "_lam" in n else gen.I2SB_DC["dc_lam"]
            assert i2["dc_lam"] == lam, n
        assert c["paths"]["save_dir"].split("/")[-2].endswith("_supp"), n


def test_bridge_tgvn_trains_on_offline_pairs_with_its_own_data_consistency():
    """sbtgvn_c6_rt_*: BridgeTGVN on offline pairs -- the pair carries y, E and the side k-space
    (TGVN's guide), from both starts, support-masked, no CG anywhere -- and the cells' configs."""
    import subprocess
    from models.tgvn import BridgeTGVN
    from training.i2sb_recon import _offline_pair
    (b, _) = paired_phantom(3)
    tiny = dict(num_cascades=2, sens_chans=4, sens_pools=2, chans=4, pools=2, kind="brownian",
                tau=TAU, n_points=N)
    torch.manual_seed(0)
    net = BridgeTGVN(guided=True, cond_sigma=True, **tiny)
    x0, x1, y, E, sn, _, _, guide = _offline_pair(b, "cpu", x1_source="guide", net=net, **OFF_KW)
    assert guide is not None and torch.equal(guide, b[5])         # the side k-space, fully sampled
    dl = DataLoader(TensorDataset(*b), batch_size=1, shuffle=False)
    base = dict(num_epochs=1, steps_per_epoch=2, val_every_epochs=1, kind="brownian", tau=TAU,
                n_points=N, R=4, acs_lines=8, kspace_type="measurement_awgn",
                online_smaps="espirit", online_smaps_kws={"phase_correct": True, "kernel_size": 4},
                guide_maps="operator", train_pairs="offline", use_organ_mask=True,
                val_mode="single_pass", val_step=None, val_seed=0, noise_std=(0.0, 0.001),
                val_noise_std=0.0, dc_iters=0)
    # offline pairs (the pair builds y, E, the side k-space) and measured ones (online ESPIRiT per
    # step, phase-corrected: what the sbtgvn_c6_rt cells use since 2026-11-30)
    for x1s, pairs in (("guide", "offline"), ("adjoint", "offline"),
                       ("guide", "measured"), ("adjoint", "measured")):
        with tempfile.TemporaryDirectory() as d:
            torch.manual_seed(0)
            net = BridgeTGVN(guided=True, cond_sigma=True, **tiny)
            before = [p.detach().clone() for p in net.parameters()]
            w = FakeWandb()
            train_i2sb_recon(net, torch.optim.Adam(net.parameters(), lr=1e-3), None, "cpu", dl,
                             DataLoader(TensorDataset(*paired_phantom(1, seed=1)[0]),
                                        batch_size=1), save_dir=d, wandb=w,
                             **dict(base, x1_source=x1s, train_pairs=pairs))
            assert any(not torch.equal(p, q) for p, q in zip(before, net.parameters())), \
                (x1s, pairs)
            psnr = [v["val/psnr"] for _, v in w.calls if "val/psnr" in v]
            assert psnr and np.isfinite(psnr[-1]), (x1s, pairs)
    with tempfile.TemporaryDirectory() as out:
        subprocess.run([sys.executable, os.path.join(REPO, "scripts",
                                                     "make_guided_recon_configs.py"),
                        "--out", out, "--support-mask", "--tau", "0.19", "--models",
                        "sbtgvn_c6_rt_guide", "sbtgvn_c6_rt_zf"],
                       check=True, cwd=REPO, stdout=subprocess.DEVNULL)
        for tag, src in (("guide", "guide"), ("zf", "adjoint")):
            with open(os.path.join(out, "knee", "guided",
                                   f"sbtgvn_c6_rt_{tag}_R8_g1_tau0.19.json")) as f:
                c = json.load(f)
            i2, p = c["i2sb"], c["model"]["params"]
            assert c["model"]["type"] == "BridgeTGVN" and p["num_cascades"] == 6
            assert p["tau"] == i2["tau"] == 0.19 and i2["x1_source"] == src
            assert i2["dc_iters"] == 0 and i2.get("train_dc_iters", 0) == 0
            assert i2["train_pairs"] == "measured" and i2["support_thresh"] == 0.9
            assert c["training"]["crop"] is None and c["training"]["use_organ_mask"] is True
            assert c["data"]["train"]["pad_multiple"] == 1


def test_offline_operator_maps_for_tgvn_have_unit_norm_everywhere():
    """Offline maps are 0 outside the support (ESPIRiT eig 0.9). For a net that reads E, the pair's
    E gets unit-norm maps everywhere (fill_maps) -- TGVN's trust projector is singular otherwise
    and its output explodes (2026-11-30 crash). x0 is unchanged; with fill, BridgeTGVN stays
    bounded on support-cut maps."""
    from models.tgvn import BridgeTGVN
    from sb.base import forward_sample, forward_std
    from sb.i2sb_recon import predict_x0_recon
    from training.i2sb_recon import _offline_pair
    (b, _) = paired_phantom(1)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, H), indexing="ij")
    b = list(b)
    b[1] = b[1] * ((yy ** 2 + xx ** 2) < 0.8)                      # cut to a support
    torch.manual_seed(0)
    net = BridgeTGVN(guided=True, cond_sigma=True, num_cascades=2, sens_chans=4, sens_pools=2,
                     chans=8, pools=2, kind="brownian", tau=0.19, n_points=N).eval()
    sched = build_schedule(kind="brownian", tau=0.19, n_points=N)
    kw = dict(OFF_KW, noise_std=0.0)
    peak = {}
    for fill in (False, True):
        x0, x1, y, E, sn, *_, guide = _offline_pair(b, "cpu", x1_source="guide", net=net,
                                                     fill_maps=fill, **kw)
        S = next(o.smaps for o in E.ops if hasattr(o, "smaps"))
        rss = S.abs().pow(2).sum(1).sqrt()
        if fill:
            assert torch.allclose(rss, torch.ones_like(rss), atol=1e-4)
        else:
            assert float(rss.min()) == 0.0
        st = torch.tensor([999])
        with torch.no_grad():
            out = predict_x0_recon(net, forward_sample(sched, st, x0, x1),
                                   forward_std(sched, st, xdim=x0.shape[1:]), x1=x1, y=y, E=E,
                                   sigma_n=sn, guide=guide)
        peak[fill] = float(out.abs().max())
    x0_nofill = _offline_pair(b, "cpu", x1_source="guide", **kw)[0]
    assert torch.allclose(x0, x0_nofill)                               # the target is the same
    assert peak[True] < 10 * float(x0.abs().max()) < peak[False], peak


def test_non_finite_steps_are_skipped_then_fatal():
    """A step with a non-finite loss is NOT applied (the weights stay finite); more than
    MAX_SKIPPED_FRACTION of an epoch stops the run."""
    from training.recon import MAX_SKIPPED_FRACTION

    class Flaky(torch.nn.Module):
        def __init__(self, bad):
            super().__init__()
            self.inner, self.bad, self.calls = make_net(cond_x1=True), set(bad), 0
            self.image_domain_only = True

        def forward(self, *a, **k):
            out, aux = self.inner(*a, **k)
            self.calls += 1
            return (out * float("nan") if self.calls in self.bad else out), aux
    (b, _) = paired_phantom(4)
    dl = DataLoader(TensorDataset(*b), batch_size=1, shuffle=False)
    base = dict(num_epochs=1, steps_per_epoch=10, val_every_epochs=0, kind="brownian", tau=TAU,
                n_points=N, R=4, acs_lines=8, kspace_type="measurement_awgn",
                online_smaps="espirit", online_smaps_kws={"phase_correct": True},
                x1_source="guide", guide_maps="operator", train_pairs="offline")
    with tempfile.TemporaryDirectory() as d:
        net = Flaky({3})
        train_i2sb_recon(net, torch.optim.Adam(net.parameters(), lr=1e-3), None, "cpu", dl, None,
                         save_dir=d, **base)
        assert all(torch.isfinite(p).all() for p in net.parameters())
        n_bad = int(MAX_SKIPPED_FRACTION * 10) + 1
        net = Flaky(set(range(1, n_bad + 1)))
        raises(RuntimeError, lambda: train_i2sb_recon(
            net, torch.optim.Adam(net.parameters(), lr=1e-3), None, "cpu", dl, None,
            save_dir=d, **base), "non-finite")


def test_kspace_hybrid_fills_the_unmeasured_lines_from_the_guide():
    """kspace_hybrid: the target's measured lines + the guide's elsewhere. A guide equal to the
    target gives the fully-sampled image exactly; a guide that is the target times a constant
    complex factor is undone by 'phase' and 'ratio' (not by the raw splice); the measured lines
    of the hybrid's coil k-space are the measurement's."""
    from operators.fourier import fftc, ifftc
    from physics.mask import get_mask_cached
    from sb.i2sb_recon import kspace_hybrid
    (b, S) = paired_phantom(1)
    k, maps = b[0], b[1]
    mask = get_mask_cached(b[2], R=4, acs_lines=8, mode="uniform")
    E = Mask(mask) @ FFT2D() @ Sense(maps)
    y = mask * k
    full = (maps.conj() * ifftc(k)).sum(1, keepdim=True)
    for a in ("none", "phase"):
        assert torch.allclose(kspace_hybrid(y, E, k, align=a), full, atol=1e-4), a
    # the ratio is regularized (shrinks where the low-res guide is dark): close, not exact
    r = kspace_hybrid(y, E, k, align="ratio")
    assert float((r - full).norm() / full.norm()) < 0.05
    g = k * (2.0 * np.exp(1j * 0.9))
    err = {a: float((kspace_hybrid(y, E, g, align=a) - full).norm() / full.norm())
           for a in ("none", "phase", "ratio")}
    # the raw splice is wrong only on the unmeasured lines (the measured ones, ACS included, are
    # exact): ~25% here; both alignments undo the factor
    assert err["none"] > 0.1 and err["phase"] < 1e-3 and err["ratio"] < 0.05, err
    zf = E.adjoint(y)
    assert float((zf - full).norm() / full.norm()) > err["ratio"]


def test_hybrid_bridge_start_is_data_plus_guide_null_space():
    """x1_source "hybrid*": with unit-norm maps x1 = E^H y + (I - E^H E) x_g exactly; a guide
    equal to the target gives the target; 'phase' undoes a constant complex factor on the guide;
    the starts need the guide image."""
    from sb.i2sb_recon import X1_SOURCES, guide_hybrid, needs_guide_image
    (b, S) = paired_phantom(2)
    k, image = b[0], b[2]
    maps = S.unsqueeze(0).expand(2, -1, -1, -1)                         # unit norm everywhere
    mask = get_mask_cached(image, R=4, acs_lines=8, mode="uniform")
    E = Mask(mask) @ FFT2D() @ Sense(maps)
    x0 = Sense(maps).adjoint(__import__("operators.fourier", fromlist=["ifftc"]).ifftc(k))
    y = E.forward(x0)
    xg = Sense(maps).adjoint(__import__("operators.fourier", fromlist=["ifftc"]).ifftc(b[5]))
    want = E.adjoint(y) + xg - E.adjoint(E.forward(xg))
    assert torch.allclose(bridge_start(y, E, "hybrid", guide_image=xg), want, atol=1e-5)
    assert torch.allclose(guide_hybrid(y, E, x0), x0, atol=1e-5)
    off = x0 * torch.tensor(2.0 * np.exp(1j * 0.9), dtype=x0.dtype)
    rel = lambda a: float((a - x0).norm() / x0.norm())                   # noqa: E731
    assert rel(bridge_start(y, E, "hybrid_phase", guide_image=off)) < 1e-3
    assert rel(bridge_start(y, E, "hybrid", guide_image=off)) > 0.1
    assert rel(bridge_start(y, E, "hybrid_ratio", guide_image=off)) < 0.05
    # the measured lines dominate: closer to x0 than the guide itself or the zero-filled image
    h = bridge_start(y, E, "hybrid_phase", guide_image=xg)
    assert rel(h) < min(rel(xg), rel(E.adjoint(y)))
    assert all(needs_guide_image(s) for s in X1_SOURCES if s.startswith("hybrid"))
    assert not needs_guide_image("adjoint")
    raises(ValueError, lambda: bridge_start(y, E, "hybrid_phase"), "needs the guide image")
    raises(ValueError, lambda: bridge_start(y, E, "hybrid_x"), "not supported")


def test_hybrid_start_on_offline_and_measured_pairs():
    """The offline pair's hybrid start is the guide start's image spliced into ITS measurement;
    it needs the measurement; the loop trains with it on offline pairs and on measured ones."""
    from training.i2sb_recon import _offline_pair
    (b, _) = paired_phantom(2)
    _, xg, *_ = _offline_pair(b, "cpu", x1_source="guide", **OFF_KW)
    _, x1, y, E, *_ = _offline_pair(b, "cpu", x1_source="hybrid_phase", **OFF_KW)
    assert torch.allclose(x1, bridge_start(y, E, "hybrid_phase", guide_image=xg), atol=1e-6)
    raises(ValueError, lambda: _offline_pair(b, "cpu", x1_source="hybrid", acs_lines=8,
                                             center_frac=None), "need a measurement")
    dl = DataLoader(TensorDataset(*paired_phantom(4)[0]), batch_size=2, shuffle=False)
    base = dict(num_epochs=1, steps_per_epoch=2, val_every_epochs=1, kind="brownian", tau=TAU,
                n_points=N, R=4, acs_lines=8, kspace_type="measurement_awgn",
                online_smaps="espirit", online_smaps_kws={"phase_correct": True},
                guide_maps="operator")
    for pairs, src in (("offline", "hybrid_phase"), ("measured", "hybrid_ratio"),
                       ("offline", "hybrid")):
        with tempfile.TemporaryDirectory() as d:
            net = make_net(cond_x1=True)
            before = [p.detach().clone() for p in net.parameters()]
            train_i2sb_recon(net, torch.optim.Adam(net.parameters(), lr=1e-3), None, "cpu", dl,
                             dl, save_dir=d, **dict(base, train_pairs=pairs, x1_source=src))
            assert any(not torch.equal(a, c) for a, c in zip(before, net.parameters())), src


def test_ascent_is_the_bridge_sampler_in_the_ve_coordinate():
    """sb/ascent.py: on the bridge's own schedule with zeta 'ddpm' the ascent IS i2sb_recon_sample
    (same noise draws); the swapped schedules share its endpoints and NFE; zeta 0 is
    deterministic; an oracle regressor lands on x0 under every schedule and rule."""
    from sb.ascent import ascent_sample, schedule_steps, sigma_eff
    from sb.base import space_indices
    _, smaps, image, _, _ = phantom(2)
    E = operator(smaps, image)
    y = E(image)
    sched = build_schedule(kind="brownian", tau=TAU, n_points=N)
    net = make_net(cond_x1=True).eval()
    x1 = E.adjoint(y)
    for nfe in (8, 20):
        torch.manual_seed(3)
        ref = i2sb_recon_sample(net, y, E, sched, x1=x1, nfe=nfe, verbose=False)[0]
        torch.manual_seed(3)
        got = ascent_sample(net, y, E, sched, x1, schedule_steps(sched, "bridge", nfe))
        assert float((got - ref).norm() / ref.norm()) < 1e-4, nfe
        b = space_indices(N, nfe + 1)
        assert schedule_steps(sched, "bridge", nfe) == b
        s = sigma_eff(sched)
        for kind in ("geometric", "linear"):
            st = schedule_steps(sched, kind, nfe)
            assert len(st) == nfe + 1 and st[0] == 0 and st[-1] == N - 1
            assert st == sorted(set(st))
            assert abs(float(s[st[-2]]) - float(s[b[-2]])) < 0.05 * float(s[b[-2]])
            assert abs(float(s[st[1]]) - float(s[b[1]])) < 0.05 * float(s[b[1]])
    st = schedule_steps(sched, "geometric", 10)
    outs = []
    for seed in (0, 1):
        torch.manual_seed(seed)
        outs.append(ascent_sample(net, y, E, sched, x1, st, zeta=0.0))
    assert torch.equal(outs[0], outs[1])

    def oracle(x_t, sigma=None, **_):
        return image, None
    for kind in ("bridge", "geometric", "linear"):
        for zeta in ("ddpm", 0.0, 0.5, 1.0):
            torch.manual_seed(0)
            rec = ascent_sample(oracle, y, E, sched, x1, schedule_steps(sched, kind, 10),
                                zeta=zeta)
            err = float((rec - image).abs().max() / image.abs().max())
            assert err < 0.05, (kind, zeta, err)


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
            traceback.print_exc(limit=6)
            print(f"  FAIL  {name}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
