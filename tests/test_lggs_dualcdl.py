"""LGGS at the DualCDL repo's prior settings (scripts/make_guided_recon_configs.py lggs_dualcdl) and the
group prox's anchor xi~ = max(xi, c |z|) (models/prox.py GroupThreshold(anchor=))."""
import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from models.guided_prox import GuidedGroupThreshold  # noqa: E402
from models.prox import GroupThreshold  # noqa: E402
from operators import FFT2D, Mask, Sense  # noqa: E402

H = W = 24


def _rand(*shape, seed=0, dtype=torch.complex64):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g, dtype=dtype)


def _planar(z):
    return torch.cat([z.real, z.imag], dim=1)


def test_anchor_bounds_the_group_clip_and_is_off_at_zero():
    """With anchor c the dual clip z min(1, tau / xi~) stays within tau / c per atom, whatever the
    similarity; at c = 0 the prox is the one before; complex and planar codes agree."""
    torch.manual_seed(0)
    z = 50.0 * _rand(2, 8, 10, 10)                         # loud codes: the clip binds
    for c in (0.0, 0.25, 1.0):
        torch.manual_seed(1)
        p = GroupThreshold(8, Mh=4, window=5, tau0=0.3, anchor=c)
        if c == 0.0:
            torch.manual_seed(1)
            ref = GroupThreshold(8, Mh=4, window=5, tau0=0.3)
            assert torch.allclose(p.fenchel(z)[0], ref.fenchel(z)[0])
        out, _ = p.fenchel(z)
        outp, _ = p.fenchel(_planar(z))
        assert torch.allclose(_planar(out), outp, atol=1e-5), c
        if c:
            tau = p.tau(None, ref=z)
            assert bool((out.abs() <= tau / c + 1e-4).all()), c
    try:
        GroupThreshold(8, Mh=4, window=5, anchor=1.5)
    except ValueError:
        pass
    else:
        raise AssertionError("an anchor outside [0, 1] must be refused")


def test_anchor_inside_the_fused_clip():
    """The anchor formed inside the fused planar clip (models/clip_triton.py, emulated on the CPU
    through its autograd Function) is the eager chain's max(xi, c |z|): outputs and gradients,
    clip and shrink; and the hand-written backward is the autograd of its own forward."""
    import models.clip_triton as ct
    from models.prox import SoftThreshold
    torch.manual_seed(0)
    keep = (ct.EMULATE, SoftThreshold.FUSED, SoftThreshold.FUSED_GRAD)
    try:
        for dual in (True, False):
            torch.manual_seed(1)
            p = GroupThreshold(8, Mh=4, window=5, tau0=0.3, anchor=0.25)
            z0 = _planar(50.0 * _rand(2, 8, 10, 10))
            gy = torch.randn_like(z0)
            outs = []
            for fused in (False, True):
                ct.EMULATE, SoftThreshold.FUSED, SoftThreshold.FUSED_GRAD = fused, fused, fused
                z = z0.clone().requires_grad_(True)
                o = p.fenchel(z)[0] if dual else p._planar_prox(z, None, None, dual=False)[0]
                gz, *gp = torch.autograd.grad((o * gy).sum(), [z] + list(p.parameters()),
                                              allow_unused=True)
                outs.append((o.detach(), gz, gp))
            (o0, g0, p0), (o1, g1, p1) = outs
            assert torch.allclose(o0, o1, atol=1e-5), dual
            assert torch.allclose(g0, g1, atol=1e-4, rtol=1e-4), (dual, (g0 - g1).abs().max())
            for a, b in zip(p0, p1):
                if a is not None:
                    assert torch.allclose(a, b, atol=1e-4, rtol=1e-4), dual
        # the eager backward formula against autograd of the eager forward, anchor binding
        z = _planar(_rand(1, 6, 7, 7, seed=4) * 3).requires_grad_(True)
        xi = (torch.rand(1, 6, 7, 7) * 2).requires_grad_(True)
        t4 = torch.full((1, 6, 1, 1), 0.7, requires_grad=True)
        g = torch.randn_like(z)
        for dual in (True, False):
            out = ct._eager_scale_forward(z, xi, t4, 1e-6, dual, anchor=0.5)
            ref = torch.autograd.grad((out * g).sum(), (z, xi, t4))
            got = ct._eager_scale_backward(z.detach(), xi.detach(), t4.detach(), g, 1e-6, dual, 0.5)
            for a, b in zip(got, ref):
                assert torch.allclose(a, b.reshape(a.shape), atol=1e-5), dual
    finally:
        ct.EMULATE, SoftThreshold.FUSED, SoftThreshold.FUSED_GRAD = keep


def test_guided_prox_anchor():
    torch.manual_seed(0)
    z, g = 50.0 * _rand(1, 8, 12, 12), 50.0 * _rand(1, 8, 12, 12, seed=1)
    p = GuidedGroupThreshold(8, Mh=4, window=1, guide_window=3, tau0=0.3, anchor=0.25)
    out, _ = p.forward(z, guide=g, dual=True)
    outp, _ = p.forward(_planar(z), guide=_planar(g), dual=True)
    tau = p.tau(None, ref=z)
    assert bool((out.abs() <= tau / 0.25 + 1e-4).all())
    assert torch.allclose(_planar(out), outp, atol=1e-4)


def test_complex_pixel_conv():
    """W_i = 0 is PixelConv; otherwise (W_r + i W_i) z on complex and planar codes alike, and
    equivariant to a common phase (complex-linear)."""
    from models.prox import ComplexPixelConv, PixelConv
    torch.manual_seed(0)
    c, r = ComplexPixelConv(6, 4), PixelConv(6, 4)
    r.conv.weight.data.copy_(c.conv.weight.data)
    z = _rand(2, 6, 5, 7)
    assert torch.allclose(c(z), r(z), atol=1e-6)
    with torch.no_grad():
        c.weight_imag.normal_()
    W = torch.complex(c.conv.weight[:, :, 0, 0], c.weight_imag[:, :, 0, 0])
    ref = torch.einsum("om,bmhw->bohw", W, z)
    assert torch.allclose(c(z), ref, atol=1e-5)
    assert torch.allclose(c(_planar(z)), _planar(ref), atol=1e-5)
    ph = torch.tensor(complex(0.6, 0.8), dtype=torch.complex64)
    assert torch.allclose(c(ph * z), ph * c(z), atol=1e-5)
    for bad in (lambda: ComplexPixelConv(6, 4, groups=2), lambda: c(z.real)):
        try:
            bad()
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError("must be refused")


def _small_lggs(**extra):
    from models.guided_lpds import LGGSNet
    torch.manual_seed(0)
    return LGGSNet(K=3, M=8, P=3, s=2, Mh=4, guide_window=3, attn_backend="gather", **extra)


def test_complex_proj_starts_real_and_composes_with_the_guide():
    """complex_proj: the untrained net is the real-W one (imaginary parts 0); with W_i != 0 the
    fused guide projection (ProjectedGuide) equals the latent path W (A w)."""
    from models.guided_prox import ProjectedGuide
    from models.prox import ComplexPixelConv
    maps = _rand(1, 3, H, W, seed=5)
    maps = maps / maps.abs().pow(2).sum(1, keepdim=True).sqrt()
    E = Mask(torch.ones(1, 1, H, W)) @ FFT2D() @ Sense(maps)
    xt, guide = _rand(1, 1, H, W, seed=2), _rand(1, 1, H, W, seed=3)
    y = E(xt)

    def out(net):
        return net(y, guide=guide, E=E, sigma=torch.tensor(0.0))[0]
    real, cplx = _small_lggs(qk_init="torch"), _small_lggs(qk_init="torch", complex_proj=True)
    assert torch.allclose(out(cplx), out(real), atol=1e-6)
    pr = cplx.layers[0].prox.prox
    assert all(isinstance(getattr(pr, n), ComplexPixelConv) for n in ("Wtheta", "Wphi", "Walpha"))
    assert not isinstance(pr.Wbeta, ComplexPixelConv)
    with torch.no_grad():
        for n in ("Wtheta", "Wphi", "Walpha"):
            getattr(pr, n).weight_imag.normal_(0.0, 0.3)
    layer = cplx.layers[1]
    assert ProjectedGuide.supported(guide, layer.guide_A, pr)
    for planar in (False, True):
        g = ProjectedGuide(guide, layer.guide_A, pr, planar=planar)
        v = layer.guide_A(guide)
        v = _planar(v) if planar else v
        assert torch.allclose(g.phi, pr.guide_Wphi(v), atol=1e-4), planar
        assert torch.allclose(g.alpha, pr.guide_Walpha(v), atol=1e-4), planar
    o = out(cplx)
    assert not torch.allclose(o, out(real), atol=1e-4)                  # W_i acts
    o.abs().pow(2).sum().backward()
    assert pr.Wtheta.weight_imag.grad is not None and pr.Wtheta.weight_imag.grad.abs().sum() > 0


def test_zero_mean_analysis_at_init_and_after_a_step():
    net = _small_lggs(zero_mean_analysis=True)
    def means(conv):
        return conv.weight.mean(dim=(-2, -1)).abs().max()
    layer = net.layers[0]
    assert float(means(layer.analysis)) < 1e-6                         # A zero-mean
    assert float(means(layer.synthesis)) > 1e-3                         # B free
    with torch.no_grad():                                               # a step off the constraint
        for l_ in net.layers:
            w = l_.analysis.weight
            from models.base import set_weight
            set_weight(l_.analysis, w + 0.1)
    net.project()
    assert all(float(means(l_.analysis)) < 1e-6 for l_ in net.layers)
    assert all(float(l_.analysis.weight.abs().pow(2).sum(dim=(1, 2, 3)).max()) <= 1 + 1e-5
               for l_ in net.layers)                                    # and the unit ball


def test_lggs_dualcdl_cell_and_its_inits():
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import make_guided_recon_configs as gen
    from models.guided_lpds import LGGSNet
    p = gen.MODELS["lggs_dualcdl"]["model"]["params"]
    assert p == dict(gen.LGGS_PARAMS, **gen.DUALCDL_LGGS)
    want = dict(guide_window=3, Mh=16, dK=1, adj_blend=False, qk_init="torch",
                init_strategy="spectral_norm", theta0=1.0, anchor=0.25, complex_proj=True,
                zero_mean_analysis=True)
    assert all(p[k] == v for k, v in want.items()), {k: p[k] for k in want}
    assert not p.get("separate_guide_w") and p["window"] == 1 and p["sim_fun"] == "pidistance"
    assert p["prox_degrees"] == gen.LGGS_PARAMS["prox_degrees"]       # our noise model, kept
    assert gen.MODELS["lggs_dualcdl"]["speed"] == gen.MODELS["lggs"]["speed"]

    # the inits, on a small net built with the cell's prior settings
    small = dict(p, K=3, M=8, P=3, Mh=4, attn_backend="gather", triton_materialize=False)
    torch.manual_seed(0)
    net = LGGSNet(**small)
    pr = net.layers[0].prox.prox
    bound = 1.0 / (8 ** 0.5)
    assert bool((pr.Wtheta.weight.abs() <= bound + 1e-7).all())        # U(+-1/sqrt(M))
    assert torch.equal(pr.Wphi.weight, pr.Wtheta.weight)
    Wa = pr.Walpha.weight[:, :, 0, 0]
    assert bool((Wa >= 0).all()) and abs(float(torch.linalg.matrix_norm(Wa, 2)) - 1) < 1e-4
    assert torch.equal(pr.Wbeta.weight, pr.Walpha.weight)              # W_beta = W_alpha
    assert pr.anchor == 0.25 and pr.guide_window == 3 and pr.dK == 1 and not pr.adj_blend
    x = torch.ones(1, 1, H, W)
    assert torch.allclose(net.layers[1].theta(None, ref=x), torch.ones(1))   # theta0 1
    assert torch.allclose(pr.rho(None, ref=x), torch.ones(1))           # temperature from 1

    # it runs and trains on a small problem
    maps = _rand(1, 3, H, W, seed=5)
    maps = maps / maps.abs().pow(2).sum(1, keepdim=True).sqrt()
    E = Mask(torch.ones(1, 1, H, W)) @ FFT2D() @ Sense(maps)
    xt, guide = _rand(1, 1, H, W, seed=2), _rand(1, 1, H, W, seed=3)
    out = net(E(xt), guide=guide, E=E, sigma=torch.tensor(0.0))[0]
    assert out.shape == (1, 1, H, W) and bool(torch.isfinite(out).all())
    out.abs().pow(2).sum().backward()
    assert pr.Wtheta.weight.grad is not None and pr.Wtheta.weight.grad.abs().sum() > 0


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
