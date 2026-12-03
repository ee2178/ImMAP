"""Tests of the guide-split net (models/guide_split.py; notes/guide_split_objective.md).

    python tests/test_guide_split.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_guided_recon as tg            # noqa: E402,F401  (stubs for the old local torch)

import torch                              # noqa: E402

from models.guide_split import GuideSplitLayer, GuideSplitNet  # noqa: E402
from operators import FFT2D, Mask, Sense  # noqa: E402

torch.manual_seed(0)
CF = torch.complex64


def crandn(*s):
    return torch.randn(*s, dtype=CF)


def inner(a, b):
    return (a.conj() * b).sum()


def operator(H=32, W=24, C=3, R=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    mask = (torch.rand(1, 1, 1, W, generator=g) < 1.0 / R).float().expand(1, 1, H, W).clone()
    mask[..., W // 2 - 2:W // 2 + 2] = 1.0
    maps = torch.randn(1, C, H, W, dtype=CF, generator=g)
    maps = maps / maps.abs().pow(2).sum(1, keepdim=True).sqrt()
    return Mask(mask) @ FFT2D() @ Sense(maps)


def test_init_adjoints():
    """B = A^H, and Kh = K^H for any fixed gate a and gain h at init (inner-product test)."""
    L = GuideSplitLayer(M=8, Ms=6, P=5, stride=2, joint=True, k_heads=2)
    L.init_filters()
    x, z = crandn(2, 1, 16, 12), crandn(2, 8, 8, 6)
    for A, B in ((L.A_t, L.B_t), (L.A_g, L.B_g)):
        assert torch.allclose(inner(A(x), z), inner(x, B(z)), rtol=1e-4, atol=1e-4)
    s = crandn(2, 6, 8, 6)
    a = torch.rand(2, 2, 8, 6)
    h = 1 + 0.3 * crandn(2, 1, 8, 6)
    for W, Wh in ((L.W_t, L.Wh_t), (L.W_g, L.Wh_g)):
        for hh in (None, h):
            assert torch.allclose(inner(L.K(W, a, s, hh), z), inner(s, L.Kh(Wh, a, z, hh)),
                                  rtol=1e-4, atol=1e-4)


def test_cold_start_shares_whole_guide():
    """s0 = A_g w with Ms = M, and every gate at sigmoid(4) (rho0 = 0): the NCSR end."""
    L = GuideSplitLayer(M=8, P=5, stride=2, prox_kws=dict(Mh=4, guide_window=5))
    L.init_filters()
    y, w = crandn(1, 1, 16, 12), crandn(1, 1, 16, 12)
    (x, g, s, z_t, z_g, z_s), cache = L.cold_start(y, w, cache={})
    assert torch.allclose(s, L.A_g(w), atol=1e-5)
    a = L.gate_g(L.A_g(w), s)
    assert torch.allclose(a, torch.full_like(a, torch.sigmoid(torch.tensor(4.0)).item()))
    assert "Phi" in cache                         # the latent prox built its adjacency


def _check_grads(net, names):
    params = dict(net.named_parameters())
    for n in names:
        p = params[n]
        assert p.grad is not None and p.grad.abs().sum() > 0, n


SMALL = dict(M=8, P=5, s=2, Mh=4, guide_window=5, k_Mh=4)


def test_guided_forward_backward():
    E = operator()
    x_gt = crandn(1, 1, 32, 24)
    y = E.forward(x_gt)
    w = crandn(1, 1, 32, 24)
    net = GuideSplitNet(K=3, preproc="kspace", **SMALL)
    x_hat, state = net(y, guide=w, E=E)
    assert x_hat.shape == x_gt.shape and torch.isfinite(x_hat.abs()).all()
    (x_hat - x_gt).abs().pow(2).mean().backward()
    # the guide's dual reaches x two sweeps later (z_g -> s -> z_t -> x)
    _check_grads(net, ["layers.0.W_t.conv_real.weight", "layers.0.A_g.conv_real.weight",
                       "layers.1.Wh_g.conv_real.weight", "layers.1.A_t.conv_real.weight",
                       "layers.0.gate_t.bias", "layers.0.prox_s.prox.Wtheta.conv.weight"])
    assert net.layers[0].B_g is None
    # R(s)'s transforms are one module across layers
    assert net.layers[2].prox_s.prox.Wtheta is net.layers[0].prox_s.prox.Wtheta
    net.project()


def test_acs_calibrated_forward_backward():
    """acs_cal: the per-scan gain reaches K_t; beta gets a gradient."""
    E = operator()
    x_gt = crandn(1, 1, 32, 24)
    w = crandn(1, 1, 32, 24)
    net = GuideSplitNet(K=3, acs_cal=dict(acs_lines=4, sigma=3.0), **SMALL)
    h = net._acs_gain(E.forward(x_gt), E, w)
    assert h.shape == w.shape and torch.isfinite(h.abs()).all()
    x_hat, _ = net(E.forward(x_gt), guide=w, E=E)
    (x_hat - x_gt).abs().pow(2).mean().backward()
    _check_grads(net, ["layers.0.cal_beta", "layers.0.W_t.conv_real.weight"])


def test_checkpoint_layers_match():
    """checkpoint_layers: the same output and gradients (the prox cache copied per layer, so
    the recompute refreshes the adjacency exactly when the forward did; dK = 2 over K = 5)."""
    E = operator()
    x_gt, w = crandn(1, 1, 32, 24), crandn(1, 1, 32, 24)
    y = E.forward(x_gt)
    res = []
    for ck in (False, True):
        torch.manual_seed(3)
        net = GuideSplitNet(K=5, dK=2, checkpoint_layers=ck, **SMALL)
        x_hat, _ = net(y, guide=w, E=E)
        (x_hat - x_gt).abs().pow(2).mean().backward()
        res.append((x_hat.detach(), {n: p.grad.clone() for n, p in net.named_parameters()
                                     if p.grad is not None}))
    (x0, g0), (x1, g1) = res
    assert torch.allclose(x0, x1, atol=1e-6)
    assert g0.keys() == g1.keys()
    for n in g0:
        assert torch.allclose(g0[n], g1[n], rtol=1e-4, atol=1e-7), n


def test_low_rank_latent():
    """Ms < M: Wh W = I_Ms at init (semi-orthogonal), a direct-key gate, R(s) at Ms channels."""
    E = operator()
    x_gt, w = crandn(1, 1, 32, 24), crandn(1, 1, 32, 24)
    net = GuideSplitNet(K=3, **dict(SMALL, k_Mh=None), Ms=4)
    L = net.layers[0]
    W = L.W_t.weight[:, :, 0, 0]
    Wh = L.Wh_t.weight[:, :, 0, 0]
    assert torch.allclose(Wh @ W, torch.eye(4, dtype=CF), atol=1e-5)
    assert L.gate_t.Wk is None and L.prox_s.prox.M == 4
    x_hat, state = net(E.forward(x_gt), guide=w, E=E)
    assert state[2].shape[1] == 4 and state[5].shape[1] == 4
    (x_hat - x_gt).abs().pow(2).mean().backward()
    _check_grads(net, ["layers.0.gate_t.rho", "layers.1.Wh_g.conv_real.weight",
                       "layers.0.W_t.conv_real.weight"])


def test_joint_forward_backward():
    E_t, E_g = operator(seed=0), operator(seed=1)
    x_gt, g_gt = crandn(1, 1, 32, 24), crandn(1, 1, 32, 24)
    net = GuideSplitNet(K=3, Ms=6, joint=True, preproc="kspace", **SMALL)
    x_hat, state, g_hat = net(E_t.forward(x_gt), E=E_t, y_g=E_g.forward(g_gt), E_g=E_g)
    assert x_hat.shape == x_gt.shape and g_hat.shape == g_gt.shape
    loss = (x_hat - x_gt).abs().pow(2).mean() + (g_hat - g_gt).abs().pow(2).mean()
    loss.backward()
    _check_grads(net, ["layers.1.B_g.conv_real.weight", "layers.1.A_g.conv_real.weight",
                       "layers.0.W_g.conv_real.weight", "layers.1.A_t.conv_real.weight"])


def test_guided_ignores_guide_measurement_args():
    """Guided mode: g stays the given guide through every layer."""
    E = operator()
    y, w = E.forward(crandn(1, 1, 32, 24)), crandn(1, 1, 32, 24)
    net = GuideSplitNet(K=2, **SMALL)
    _, state = net(y, guide=w, E=E)
    w_prep = net._prep_guide(w, state[0])
    assert torch.allclose(state[1], w_prep)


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
