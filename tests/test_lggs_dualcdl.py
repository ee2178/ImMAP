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


def test_guided_prox_anchor():
    torch.manual_seed(0)
    z, g = 50.0 * _rand(1, 8, 12, 12), 50.0 * _rand(1, 8, 12, 12, seed=1)
    p = GuidedGroupThreshold(8, Mh=4, window=1, guide_window=3, tau0=0.3, anchor=0.25)
    out, _ = p.forward(z, guide=g, dual=True)
    outp, _ = p.forward(_planar(z), guide=_planar(g), dual=True)
    tau = p.tau(None, ref=z)
    assert bool((out.abs() <= tau / 0.25 + 1e-4).all())
    assert torch.allclose(_planar(out), outp, atol=1e-4)


def test_lggs_dualcdl_cell_and_its_inits():
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import make_guided_recon_configs as gen
    from models.guided_lpds import LGGSNet
    p = gen.MODELS["lggs_dualcdl"]["model"]["params"]
    assert p == dict(gen.LGGS_PARAMS, **gen.DUALCDL_LGGS)
    want = dict(guide_window=3, Mh=16, dK=1, adj_blend=False, qk_init="torch",
                init_strategy="spectral_norm", theta0=1.0, anchor=0.25)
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
