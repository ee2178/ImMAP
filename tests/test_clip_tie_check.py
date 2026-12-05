"""The planar clip kernel's backward self-check (models/clip_triton.py::_backward_impl) on the CPU.

A dual the previous layer clipped and that got no update since sits at |z| = t exactly. There
the kernel (sqrt) and the eager formula (hypot) may take opposite branches of `q <= 1`. The
check therefore runs with g zeroed at the ties (`_tie_mask`), where both branches give 0, and
compares the rest strictly (`_backward_err`). A kernel that is actually wrong must still fail.
The "kernel" is stood in for by the eager formula with its branch flipped at the ties (t
nudged by 1e-7), or with its result scaled.

    python tests/test_clip_tie_check.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.clip_triton import _backward_err, _eager_backward, _tie_mask   # noqa: E402

EPS = 1e-6


def _tied_dual(B=2, M=6, H=16, W=12, frac=0.3, seed=0):
    """(z planar (B, 2M, H, W), t4 (1, M, 1, 1), g): a fraction of the entries exactly at |z| = t."""
    gen = torch.Generator().manual_seed(seed)
    zc = torch.randn(B, M, H, W, dtype=torch.complex64, generator=gen)
    t = 0.5 + torch.rand(M, generator=gen)
    t4 = t.view(1, M, 1, 1)
    tie = torch.rand(B, M, H, W, generator=gen) < frac
    zc = torch.where(tie, zc / zc.abs() * t4, zc)          # clipped earlier: |z| = t
    z = torch.cat([zc.real, zc.imag], dim=1).contiguous()
    g = torch.randn(z.shape, generator=gen)
    return z, t4, g


def _flipped(z, t4, g):
    """The stand-in kernel: the eager backward with every tie on the inactive branch."""
    return _eager_backward(z, t4 * (1 - 1e-7), g, EPS, True)


def test_tie_mask_finds_the_ties():
    z, t4, g = _tied_dual(frac=0.3)
    m = _tie_mask(z, t4, EPS)
    assert m.shape == z.shape and 0.2 < m.float().mean() < 0.4
    z0, t40, _ = _tied_dual(frac=0.0)
    assert not _tie_mask(z0, t40, EPS).any()


def test_ties_pass():
    """With g as is, the flipped branch is an O(1) gap (what disabled the kernel); with g zeroed
    at the ties, the check passes."""
    z, t4, g = _tied_dual()
    ez0, _ = _backward_err(z, g, EPS, *_flipped(z, t4, g), *_eager_backward(z, t4, g, EPS, True))
    assert ez0 > 1e-2, f"the stand-in should reproduce the tie gap, got {ez0:.1e}"
    gc = g.masked_fill(_tie_mask(z, t4, EPS), 0.0)
    ez, et = _backward_err(z, gc, EPS, *_flipped(z, t4, gc), *_eager_backward(z, t4, gc, EPS, True))
    assert ez < 1e-4 and et < 1e-4, (ez, et)


def test_wrong_kernel_still_fails():
    """A real error (dL/dz or dL/dt off by 1%) is still caught with g zeroed at the ties."""
    z, t4, g = _tied_dual()
    gc = g.masked_fill(_tie_mask(z, t4, EPS), 0.0)
    rz, rt = _eager_backward(z, t4, gc, EPS, True)
    assert _backward_err(z, gc, EPS, rz * 1.01, rt, rz, rt)[0] > 1e-4
    assert _backward_err(z, gc, EPS, rz, rt * 1.01, rz, rt)[1] > 1e-4


def test_exact_match_is_zero():
    z, t4, g = _tied_dual(frac=0.0)
    rz, rt = _eager_backward(z, t4, g, EPS, True)
    assert _backward_err(z, g, EPS, rz, rt, rz, rt) == (0.0, 0.0)


def main():
    tests = sorted((n, f) for n, f in globals().items() if n.startswith("test_") and callable(f))
    for name, fn in tests:
        fn()
        print(f"  ok    {name}")
    print(f"{len(tests)}/{len(tests)} passed")


if __name__ == "__main__":
    main()
