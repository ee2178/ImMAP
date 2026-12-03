"""LGGS's guide key map beyond the 1x1 (models/guided_prox.py::GuideKeyNet, `guide_key`)."""
import math
import os
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from models.guided_prox import GUIDE_KEYS, GuideKeyNet, GuidedGroupThreshold, ProjectedGuide  # noqa: E402
from models.prox import PixelConv  # noqa: E402
from operators import FFT2D, Mask, Sense  # noqa: E402

KINDS = GUIDE_KEYS[1:]
H = W = 24


def _rand(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g, dtype=torch.complex64)


def _perturb(net, scale=0.05):
    """Give every weight (zero-initialised last layers included) some random value."""
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(scale * torch.randn(p.shape, generator=g))


def test_starts_as_the_1x1_on_complex_and_planar_codes():
    base = PixelConv(12, 6)
    z = _rand(2, 12, 10, 9)
    planar = torch.cat([z.real, z.imag], dim=1)
    for kind in KINDS:
        net = GuideKeyNet(base, kind, width=4)
        ref = base(z)
        assert torch.allclose(net(z), ref, atol=1e-6), kind
        assert torch.allclose(net(planar), torch.cat([ref.real, ref.imag], 1), atol=1e-6), kind
        k = net.weight.shape[-1] // 2                    # the linear path IS the 1x1 (centre tap)
        assert torch.equal(net.weight[..., k:k + 1, k:k + 1], base.weight), kind
        assert torch.allclose(net.weight.abs().sum(), base.weight.abs().sum()), kind


def test_phase_equivariant_and_trainable():
    """A global phase on the guide codes rotates the keys (the soft threshold, not a ReLU on
    Re / Im); the branch's every parameter gets a gradient once its last layer is nonzero."""
    base = PixelConv(12, 6)
    z = _rand(1, 12, 16, 16)
    for kind in KINDS:
        net = GuideKeyNet(base, kind, width=4)
        _perturb(net)
        with torch.no_grad():                       # thresholds that actually cut
            for m in net.modules():
                if hasattr(m, "t"):
                    m.t.fill_(1e-3)
        ph = torch.tensor(np.exp(1j * 0.7), dtype=torch.complex64)
        assert torch.allclose(net(ph * z), ph * net(z), atol=1e-5), kind
        net(z).abs().pow(2).sum().backward()
        assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters()), kind


def test_sizes():
    """At LGGS's 169 -> 64 codes: the 3x3 ~97k, the 1x1 + 3x3 x2 ~145k, the UNet (width 32)
    ~0.43M -- all under LGGS's ~1M."""
    n = {k: sum(p.numel() for p in GuideKeyNet(PixelConv(169, 64), k).parameters())
         for k in KINDS}
    assert 90e3 < n["conv3"] < 100e3 and 140e3 < n["conv3x2"] < 150e3, n
    assert 2e5 < n["unet"] < 6e5, n


def test_guarded_and_no_precomposition():
    try:
        GuidedGroupThreshold(8, Mh=4, window=1, guide_window=3, guide_key="conv3")
    except ValueError as e:
        assert "separate_guide_w" in str(e)
    else:
        raise AssertionError("guide_key without separate_guide_w must be refused")
    try:
        GuidedGroupThreshold(8, Mh=4, window=1, guide_window=3, separate_guide_w=True,
                             guide_key="mlp")
    except ValueError as e:
        assert "guide_key" in str(e)
    else:
        raise AssertionError("an unknown guide_key must be refused")
    p = GuidedGroupThreshold(8, Mh=4, window=1, guide_window=3, separate_guide_w=True,
                             guide_key="unet", guide_key_width=4)
    assert isinstance(p.guide_Wphi, GuideKeyNet) and isinstance(p.guide_Walpha, PixelConv)

    class _A:                                       # an analysis conv ProjectedGuide accepts
        groups, complex, stride, padding = 1, False, 2, 1
        conv_real = torch.nn.Conv2d(1, 8, 3, bias=False)
        conv_imag = None
    w = torch.randn(1, 1, 8, 8)
    assert not ProjectedGuide.supported(w, _A(), p)


def test_lggs_starts_as_lggs_guide_w_and_ties_the_key_net():
    from models.guided_lpds import LGGSNet
    maps = _rand(1, 3, H, W, seed=5)
    maps = maps / maps.abs().pow(2).sum(1, keepdim=True).sqrt()
    E = Mask(torch.ones(1, 1, H, W)) @ FFT2D() @ Sense(maps)
    x, guide = _rand(1, 1, H, W, seed=2), _rand(1, 1, H, W, seed=3)
    y = E(x)
    # qk_init "torch": at Sljiva's "randn" scale a guide starts with ~no attention mass, so its
    # keys would barely move the output (the _qkrandn cells' known behaviour)
    kw = dict(K=3, M=8, P=3, s=2, Mh=4, guide_window=3, attn_backend="gather",
              separate_guide_w=True, qk_init="torch")

    def build(**extra):
        torch.manual_seed(0)
        return LGGSNet(**kw, **extra)

    def out(net):
        return net(y, guide=guide, E=E, sigma=torch.tensor(0.05))[0]

    ref = out(build()).detach()
    for kind in KINDS:
        net = build(guide_key=kind, guide_key_width=4)
        assert torch.allclose(out(net), ref, atol=1e-5), kind          # bitwise start
        pr = [layer.prox.prox for layer in net.layers]
        assert all(p.Wphi_g is pr[0].Wphi_g for p in pr), kind          # one key net, tied
        assert isinstance(pr[0].Wphi_g, GuideKeyNet)
        _perturb(pr[0].Wphi_g, scale=0.1)        # larger saturates the guide attention
        o = out(net)
        assert float((o - ref).abs().max()) > 1e-7, kind               # it acts on the guide
        o.abs().pow(2).sum().backward()
        assert all(p.grad is not None and p.grad.abs().sum() > 0
                   for p in pr[0].Wphi_g.parameters()), kind
        # a state dict round-trips (the untied-checkpoint guard accepts the tied key net)
        net2 = build(guide_key=kind, guide_key_width=4)
        net2.load_state_dict(net.state_dict())
        assert torch.allclose(out(net2), o.detach(), atol=1e-6), kind


def test_config_cells():
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import make_guided_recon_configs as gen
    base = gen.MODELS["lggs_guide_w_qkrandn"]["model"]["params"]
    for kind in KINDS:
        p = gen.MODELS[f"lggs_gkey_{kind}"]["model"]["params"]
        assert p == dict(base, guide_key=kind), kind
        assert p["separate_guide_w"] is True and p["qk_init"] == "randn"


def main():
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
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
