"""The 1-D SENSE Gram for line masks (operators/fourier.py FFT2D.sense_gram, DualCDL's ops.SenseOp):
E^H E x with F_W alone when |m|^2 is constant along the readout, against the generic A^H A.

    python tests/test_fast_gram.py
"""
import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from operators import FFT2D, Mask, Sense  # noqa: E402
from operators.fourier import fftc, ifftc  # noqa: E402


def _rand(*shape, seed=0, dtype=torch.complex128):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g, dtype=dtype)


def _maps(B, C, H, W, seed=1):
    s = _rand(B, C, H, W, seed=seed)
    return s / s.abs().pow(2).sum(1, keepdim=True).sqrt()


def _cols(B, H, W, R=4, seed=2, broadcast=False):
    g = torch.Generator().manual_seed(seed)
    m = (torch.rand(B, 1, 1, W, generator=g) < 1.0 / R).to(torch.float64)
    m[..., W // 2 - 2:W // 2 + 2] = 1
    return m if broadcast else m.expand(B, 1, H, W).clone()


def _reference(x, s, m):
    return (s.conj() * ifftc(m.conj() * m * fftc(s * x))).sum(1, keepdim=True)


def test_line_masks_take_the_1d_form_and_agree():
    for H, W in ((24, 18), (25, 17), (32, 31)):
        B, C = 2, 5
        x, s = _rand(B, 1, H, W, seed=3), _maps(B, C, H, W)
        cases = {"cols": _cols(B, H, W), "cols broadcast": _cols(B, H, W, broadcast=True),
                 "rows": _cols(B, W, H).transpose(-2, -1).contiguous()}
        for name, m in cases.items():
            E = Mask(m) @ FFT2D() @ Sense(s)
            got = E.gram(x)
            assert E.ops[1]._gram_weight(m)[1] is not None, name
            ref = _reference(x, s, m)
            err = float((got - ref).abs().max() / ref.abs().max())
            assert err < 1e-12, (name, H, W, err)


def test_point_masks_keep_the_2d_form():
    B, C, H, W = 1, 4, 20, 16
    g = torch.Generator().manual_seed(5)
    m = (torch.rand(B, 1, H, W, generator=g) < 0.3).to(torch.float64)
    x, s = _rand(B, 1, H, W, seed=6), _maps(B, C, H, W)
    E = Mask(m) @ FFT2D() @ Sense(s)
    assert E.ops[1]._gram_weight(m)[1] is None
    ref = _reference(x, s, m)
    assert float((E.gram(x) - ref).abs().max() / ref.abs().max()) < 1e-12


def test_float32_and_gradients():
    B, C, H, W = 1, 6, 40, 36
    x = _rand(B, 1, H, W, seed=7, dtype=torch.complex64).requires_grad_(True)
    s = _maps(B, C, H, W).to(torch.complex64).requires_grad_(True)
    m = _cols(B, H, W).float()
    E = Mask(m) @ FFT2D() @ Sense(s)
    got = E.gram(x)
    ref = _reference(x, s, m)
    assert float((got - ref).abs().max() / ref.abs().max()) < 1e-5
    gy = _rand(*got.shape, seed=8, dtype=torch.complex64)
    g1 = torch.autograd.grad((got * gy.conj()).real.sum(), (x, s))
    g2 = torch.autograd.grad((ref * gy.conj()).real.sum(), (x, s))
    for a, b in zip(g1, g2):
        assert float((a - b).abs().max() / b.abs().max()) < 1e-5


def test_embedded_tail_and_cache():
    """With grid transfers after Sense (the coarse levels, E @ Truncate) and across calls (the
    weight memoised against the mask)."""
    from operators.truncate import Truncate
    B, C, H, W = 1, 3, 30, 22
    s, m = _maps(B, C, H, W), _cols(B, H, W)
    T = Truncate((H + 2, W + 2), (H, W))
    E = Mask(m) @ FFT2D() @ Sense(s)
    x = _rand(B, 1, H, W, seed=9)
    a, b = E.gram(x), E.gram(2 * x)
    assert torch.allclose(b, 2 * a)
    assert E.ops[1]._gram_weight_cache[0] is m
    Et = E @ T
    assert Et._fused_gram is not None
    xt = _rand(B, 1, H + 2, W + 2, seed=10)
    ref = T.adjoint(_reference(T(xt), s, m))
    assert torch.allclose(Et.gram(xt), ref, atol=1e-12)


def test_line_axis_memoised_on_the_mask():
    """A new E every step (training) with the cached mask tensor: the axis is read off the
    tensor, not recomputed (no host sync after the first step); an expanded mask needs none."""
    from operators.fourier import FFT2D as F
    B, C, H, W = 1, 3, 16, 12
    m = _cols(B, H, W)
    assert F._line_axis(m, m.abs() ** 2) == -1 and m._immap_line_axis == -1
    m._immap_line_axis = None                     # a planted answer is what the next E uses
    assert (Mask(m) @ FFT2D() @ Sense(_maps(B, C, H, W))).ops[1]._gram_weight(m)[1] is None
    e = _cols(B, H, W, broadcast=True).expand(B, 1, H, W)
    assert e.stride(-2) == 0 and F._line_axis(e, e.abs() ** 2) == -1
    r = _cols(B, W, H, broadcast=True).transpose(-2, -1).expand(B, 1, H, W)
    assert F._line_axis(r, r.abs() ** 2) == -2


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
