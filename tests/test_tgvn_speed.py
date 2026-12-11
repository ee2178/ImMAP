"""TGVN's speed options (models/tgvn/adapter.py SPEED): fast_glue computes what upstream's glue
computes; compile_cascades too; neither changes the parameters or the state dict.

    python tests/test_tgvn_speed.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_guided_recon as tg            # noqa: E402  (stubs, MAPS, TINY_TGVN)

import pytest                             # noqa: E402
import torch                              # noqa: E402

from operators import FFT2D, Mask, Sense  # noqa: E402

H, W = 32, 24


def _problem(seed=0, C=4):
    g = torch.Generator().manual_seed(seed)
    m = torch.zeros(1, 1, H, W)
    m[..., ::3] = 1
    m[..., W // 2 - 2:W // 2 + 2] = 1
    maps = torch.complex(torch.randn(1, C, H, W, generator=g), torch.randn(1, C, H, W, generator=g))
    maps = maps / maps.abs().pow(2).sum(1, keepdim=True).sqrt()
    E = Mask(m) @ FFT2D() @ Sense(maps)
    rnd = lambda *s: torch.complex(torch.randn(*s, generator=g), torch.randn(*s, generator=g))  # noqa: E731
    x = rnd(1, 1, H, W)
    side = E.forward(rnd(1, 1, H, W))               # the side k-space (here on the same lines)
    return E, E.forward(x), side, x


def test_fast_glue_ops_match_upstream():
    from models.tgvn import adapter as A
    g = torch.Generator().manual_seed(3)
    x = torch.randn(2, 1, H, W, 2, generator=g)
    s = torch.randn(2, 5, H, W, 2, generator=g)
    k = torch.randn(2, 5, H, W, 2, generator=g)
    assert torch.allclose(A._fast_expand(x, s), A._up_expand(x, s), atol=1e-5)
    assert torch.allclose(A._fast_reduce(k, s), A._up_reduce(k, s), atol=1e-5)
    a, b = x[:1], torch.randn(1, 1, H, W, 2, generator=g)
    assert torch.allclose(A._fast_inner(a, b), A._up_inner(a, b), atol=1e-4)
    assert A._fast_inner(a, b).shape == A._up_inner(a, b).shape
    # odd sizes: the centred shifts differ between fftshift and ifftshift there
    xo, so = torch.randn(1, 1, 31, 23, 2, generator=g), torch.randn(1, 3, 31, 23, 2, generator=g)
    assert torch.allclose(A._fast_expand(xo, so), A._up_expand(xo, so), atol=1e-5)
    ko = torch.randn(1, 3, 31, 23, 2, generator=g)
    assert torch.allclose(A._fast_reduce(ko, so), A._up_reduce(ko, so), atol=1e-5)


@pytest.mark.parametrize("kw", [dict(), dict(use_smaps=True, output="complex"),
                                dict(cond_sigma=True)])
def test_fast_glue_net_matches_upstream(kw):
    """The same net (same weights) with and without fast_glue: outputs and every gradient agree;
    the state dicts are interchangeable."""
    from models.tgvn import TGVN
    E, y, side, x = _problem()
    torch.manual_seed(0)
    ref = TGVN(guided=True, **tg.TINY_TGVN, **kw)
    torch.manual_seed(0)
    fast = TGVN(guided=True, fast_glue=True, **tg.TINY_TGVN, **kw)
    fast.load_state_dict(ref.state_dict(), strict=True)
    assert set(ref.state_dict()) == set(fast.state_dict())
    sigma = torch.full((1, 1, 1, 1), 0.01)
    outs = []
    for net in (ref, fast):
        net.zero_grad(set_to_none=True)
        out, _ = net(y, E=E, sigma=sigma, guide=side)
        ((out - (x if torch.is_complex(out) else x.abs())).abs() ** 2).mean().backward()
        outs.append(out.detach())
    assert torch.allclose(outs[0], outs[1], rtol=1e-4, atol=1e-5), \
        float((outs[0] - outs[1]).abs().max())
    for (n, p), (_, q) in zip(ref.named_parameters(), fast.named_parameters()):
        assert (p.grad is None) == (q.grad is None), n
        if p.grad is not None:
            assert torch.allclose(p.grad, q.grad, rtol=1e-3, atol=1e-6), \
                (n, float((p.grad - q.grad).abs().max()), float(p.grad.abs().max()))


def test_build_model_passes_the_speed_flags():
    from models import build_model
    net = build_model({"model": {"type": "TGVN", "params": dict(
        guided=True, fast_glue=True, **tg.TINY_TGVN)}})
    assert all(c.fast_glue for c in net.net.cascades)
    assert "fast_glue" in repr(net)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
