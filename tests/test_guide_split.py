"""Tests of the guide-split DRAFT (models/guide_split.py; notes/guide_split_objective.md).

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
    """B = A^H and Kh = K^H at init (inner-product test)."""
    L = GuideSplitLayer(M=8, Ms=6, P=5, stride=2, joint=True)
    L.init_filters()
    x, z = crandn(2, 1, 16, 12), crandn(2, 8, 8, 6)
    for A, B in ((L.A_t, L.B_t), (L.A_g, L.B_g)):
        assert torch.allclose(inner(A(x), z), inner(x, B(z)), rtol=1e-4, atol=1e-4)
    s = crandn(2, 6, 8, 6)
    for K, Kh in ((L.K_t, L.Kh_t), (L.K_g, L.Kh_g)):
        assert torch.allclose(inner(K(s), z), inner(s, Kh(z)), rtol=1e-4, atol=1e-4)


def test_cold_start_shares_whole_guide():
    """s0 = A_g w with Ms = M: the net starts at the NCSR end; the guide residual starts at 0."""
    L = GuideSplitLayer(M=8, P=5, stride=2)
    L.init_filters()
    y, w = crandn(1, 1, 16, 12), crandn(1, 1, 16, 12)
    x, g, s, z_t, z_g, z_s = L.cold_start(y, w)
    assert torch.allclose(s, L.A_g(w), atol=1e-5)
    assert z_g.abs().max() < 1e-6


def _check_grads(net, names):
    for n in names:
        p = dict(net.named_parameters())[n]
        assert p.grad is not None and p.grad.abs().sum() > 0, n


def test_guided_forward_backward():
    E = operator()
    x_gt = crandn(1, 1, 32, 24)
    y = E.forward(x_gt)
    w = crandn(1, 1, 32, 24)
    net = GuideSplitNet(K=3, M=8, P=5, s=2, preproc="kspace")
    x_hat, state = net(y, guide=w, E=E)
    assert x_hat.shape == x_gt.shape and torch.isfinite(x_hat.abs()).all()
    (x_hat - x_gt).abs().pow(2).mean().backward()
    # the guide's dual reaches x two sweeps later (z_g -> s -> z_t -> x): layer 0's A_g / Kh_g
    # are the ones a 3-layer net's output depends on
    _check_grads(net, ["layers.0.K_t.conv_real.weight", "layers.0.A_g.conv_real.weight",
                       "layers.1.Kh_g.conv_real.weight", "layers.1.A_t.conv_real.weight"])
    assert net.layers[0].B_g is None
    net.project()


def test_joint_forward_backward():
    E_t, E_g = operator(seed=0), operator(seed=1)
    x_gt, g_gt = crandn(1, 1, 32, 24), crandn(1, 1, 32, 24)
    net = GuideSplitNet(K=3, M=8, Ms=6, P=5, s=2, joint=True, preproc="kspace")
    x_hat, state, g_hat = net(E_t.forward(x_gt), E=E_t, y_g=E_g.forward(g_gt), E_g=E_g)
    assert x_hat.shape == x_gt.shape and g_hat.shape == g_gt.shape
    loss = (x_hat - x_gt).abs().pow(2).mean() + (g_hat - g_gt).abs().pow(2).mean()
    loss.backward()
    _check_grads(net, ["layers.1.B_g.conv_real.weight", "layers.1.A_g.conv_real.weight",
                       "layers.0.K_g.conv_real.weight", "layers.1.A_t.conv_real.weight"])


def test_guided_ignores_guide_measurement_args():
    """Guided mode: g stays the given guide through every layer."""
    E = operator()
    y, w = E.forward(crandn(1, 1, 32, 24)), crandn(1, 1, 32, 24)
    net = GuideSplitNet(K=2, M=8, P=5, s=2)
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
