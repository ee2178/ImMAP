"""The DualCDL prior settings ported to GuideSplit (guide_split_ms32_dualcdl) and to the guide-key
LGGS cells (lggs_dualcdl_gkey_*): complex-linear key nets, zero-mean filters, the cells.

    python tests/test_dualcdl_ports.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, REPO]
import test_guided_recon as tg            # noqa: E402,F401  (stubs for the old local torch)
import test_guide_split as tgs            # noqa: E402

import numpy as np                        # noqa: E402
import torch                              # noqa: E402

from models.guide_split import GuideSplitNet  # noqa: E402
from models.guided_prox import GuideKeyNet, GuidedGroupThreshold  # noqa: E402
from models.prox import ComplexPixelConv  # noqa: E402

DUAL = dict(guide_window=3, dK=1, adj_blend=False, init_strategy="spectral_norm", theta0=1.0,
            anchor=0.25, complex_proj=True, zero_mean_analysis=True)
SMALL = dict(tgs.SMALL, Ms=4, k_Mh=None)


def _gs(**extra):
    torch.manual_seed(0)
    return GuideSplitNet(K=3, **dict(SMALL, **extra))


def _fwd(net, seed=3):
    E = tgs.operator()
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, 1, 32, 24, dtype=torch.complex64, generator=g)
    w = torch.randn(1, 1, 32, 24, dtype=torch.complex64, generator=g)
    return net(E.forward(x), guide=w, E=E)[0]


def test_guide_split_takes_the_dualcdl_settings():
    net = _gs(**DUAL)
    pr = net.layers[0].prox_s.prox
    assert pr.anchor == 0.25 and pr.complex_proj and not pr.adj_blend and pr.dK == 1
    assert pr.guide_window == 3
    assert all(isinstance(getattr(pr, n), ComplexPixelConv) for n in ("Wtheta", "Wphi", "Walpha"))
    assert all(layer.prox_s.prox.Wtheta is pr.Wtheta for layer in net.layers)     # tied
    L = net.layers[0]
    assert float(L.A_t.weight.mean(dim=(-2, -1)).abs().max()) < 1e-6
    assert float(L.A_g.weight.mean(dim=(-2, -1)).abs().max()) < 1e-6
    assert float(L.B_t.weight.mean(dim=(-2, -1)).abs().max()) > 1e-3             # B free
    from models.base import set_weight
    with torch.no_grad():
        for layer in net.layers:
            set_weight(layer.A_t, layer.A_t.weight + 0.1)
    net.project()
    assert all(float(lay.A_t.weight.mean(dim=(-2, -1)).abs().max()) < 1e-6 for lay in net.layers)
    assert torch.allclose(L.theta(None, ref=torch.ones(1, 1, 4, 4)), torch.ones(1))
    # complex projections start real: the same net without them, the same output
    no_c = _gs(**dict(DUAL, complex_proj=False))
    assert torch.allclose(_fwd(net), _fwd(no_c), atol=1e-6)
    out = _fwd(net)
    out.abs().pow(2).sum().backward()
    assert pr.Wtheta.weight_imag.grad is not None


def test_guide_split_dualcdl_planar_matches_complex():
    """The training path (planar state + compiled glue) is the same map with the DualCDL settings
    (the anchor and the complex-linear projections on planar codes)."""
    kws = dict(SMALL, **dict(DUAL, dK=1))
    kws.pop("dK")
    (o0, g0), (o1, g1) = (tgs._run(dict(kws, anchor=0.25), p) for p in (False, True))
    for a, b in zip(o0, o1):
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-5), (a - b).abs().max()
    top = max(float(v.norm()) for v in g0.values())
    for n in set(g0) & set(g1):
        err = float((g0[n] - g1[n]).norm())
        assert err <= 1e-3 * float(g0[n].norm()) + 1e-5 * top, (n, err)


def test_complex_key_nets():
    """From a complex-linear base with W_i != 0: every key net starts as the base, is complex-
    linear in its linear path and phase-equivariant, and trains."""
    torch.manual_seed(0)
    base = ComplexPixelConv(10, 6)
    with torch.no_grad():
        base.weight_imag.normal_()
    z = torch.randn(2, 10, 12, 12, dtype=torch.complex64)
    for kind in ("conv3", "conv3x2", "unet"):
        net = GuideKeyNet(base, kind, width=4)
        assert net.complex_w
        assert torch.allclose(net(z), base(z), atol=1e-5), kind
        planar = torch.cat([z.real, z.imag], 1)
        ref = base(z)
        assert torch.allclose(net(planar), torch.cat([ref.real, ref.imag], 1), atol=1e-5), kind
        tgs_perturb = torch.Generator().manual_seed(1)
        with torch.no_grad():
            for p in net.parameters():
                p.add_(0.05 * torch.randn(p.shape, generator=tgs_perturb))
            for m in net.modules():
                if hasattr(m, "t") and isinstance(m.t, torch.nn.Parameter):
                    m.t.fill_(1e-3)
        ph = torch.tensor(np.exp(1j * 0.7), dtype=torch.complex64)
        assert torch.allclose(net(ph * z), ph * net(z), atol=1e-4), kind
        net(z).abs().pow(2).sum().backward()
        assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters()), kind
    p = GuidedGroupThreshold(8, Mh=4, window=1, guide_window=3, separate_guide_w=True,
                             complex_proj=True, guide_key="unet", guide_key_width=2)
    assert isinstance(p.Wphi_g, GuideKeyNet) and p.Wphi_g.complex_w


def test_cells():
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import make_guided_recon_configs as gen
    gs = gen.MODELS["guide_split_ms32_dualcdl"]
    assert gs["model"]["params"] == dict(gen.MODELS["guide_split_ms32"]["model"]["params"],
                                         **gen.DUALCDL_LGGS)
    assert "acs_cal" not in gs and gs["speed"] == gen.MODELS["guide_split_ms32"]["speed"]
    base = gen.MODELS["lggs_dualcdl"]["model"]["params"]
    for kind in ("conv3", "conv3x2", "unet"):
        p = gen.MODELS[f"lggs_dualcdl_gkey_{kind}"]["model"]["params"]
        extra = {"guide_key_width": 16} if kind == "unet" else {}
        assert p == dict(base, separate_guide_w=True, guide_key=kind, **extra), kind
    # the key nets' sizes at LGGS's M 169 -> Mh 16, complex-linear
    n = {k: sum(q.numel() for q in GuideKeyNet(ComplexPixelConv(169, 16), k,
                                               16 if k == "unet" else None).parameters())
         for k in ("conv3", "conv3x2", "unet")}
    assert 45e3 < n["conv3"] < 55e3 and 50e3 < n["conv3x2"] < 70e3 and 1e5 < n["unet"] < 3e5, n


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
