"""ESPIRiT's per-pixel step the DualCDL way (physics/smaps.py espirit(method="fast")): G from the
kernels' cross-correlations on (2 ks - 1)^2 lags, the top eigenpair by repeated squaring.

    python tests/test_espirit_fast.py
"""
import math
import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from physics.smaps import _lag_gram, _square_top, espirit  # noqa: E402
from operators.fourier import fftc  # noqa: E402


def _accumulated_gram(Vkernel, Nx, Ny, ks):
    """espirit's G as "eigdecomp" builds it: full-grid images of every kernel, then sum."""
    Vk = torch.fft.ifft2(Vkernel.flip(-2, -1), s=(Nx, Ny), dim=(-2, -1))
    Vk = torch.fft.fftshift(Vk, dim=(-2, -1)) * (Nx * Ny)                 # (B, C, K, Nx, Ny)
    return torch.einsum("bcnxy,bdnxy->bxycd", Vk, Vk.conj()) / ks ** 2


def test_lag_gram_is_the_accumulated_gram():
    g = torch.Generator().manual_seed(0)
    for (B, C, K, ks, Nx, Ny) in ((2, 3, 5, 4, 20, 14), (1, 4, 3, 3, 17, 23), (1, 2, 6, 5, 16, 16)):
        V = torch.randn(B, C, K, ks, ks, dtype=torch.complex128, generator=g)
        ref = _accumulated_gram(V, Nx, Ny, ks)
        got = _lag_gram(V.flip(-2, -1), Nx, Ny, ks)
        err = float((got - ref).abs().max() / ref.abs().max())
        assert err < 1e-12, ((B, C, K, ks, Nx, Ny), err)


def test_square_top_is_the_top_eigenpair():
    g = torch.Generator().manual_seed(1)
    n, C = 500, 8
    A = torch.randn(n, C, C, dtype=torch.complex64, generator=g)
    U = torch.linalg.qr(A)[0]
    lam = torch.rand(n, C, generator=g) * 0.6                             # lam_2/lam_1 <= 0.6
    lam[:, 0] = 1.0
    G = U @ torch.diag_embed(lam.to(torch.complex64)) @ U.mH
    l1, v1 = _square_top(G)
    assert torch.allclose(l1, torch.ones(n), atol=1e-5)
    overlap = (U[..., 0].conj() * v1).sum(-1).abs()                       # |<u_1, v>| = 1
    assert float((1 - overlap).abs().max()) < 1e-5


def _phantom(C=8, H=48, W=40, seed=2):
    """A smooth-map multicoil phantom; k-space with its centre fully sampled."""
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij")
    obj = ((xx / 0.7) ** 2 + (yy / 0.8) ** 2 < 1).to(torch.complex64)
    obj = obj * (1 + 0.3 * torch.cos(3 * xx) * torch.sin(2 * yy))
    maps = []
    for c in range(C):
        a = 2 * math.pi * c / C
        cx, cy = 1.4 * math.cos(a), 1.4 * math.sin(a)
        mag = torch.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / 1.5)
        ph = torch.exp(1j * (0.5 * xx * math.cos(a) + 0.4 * yy * math.sin(a) + float(torch.rand(1, generator=g))))
        maps.append(mag * ph)
    S = torch.stack(maps)[None]
    S = S / S.abs().pow(2).sum(1, keepdim=True).sqrt()
    k = fftc(S * obj)
    k = k + 1e-4 * torch.randn(k.shape, dtype=torch.complex64, generator=g)
    return k, S, obj


def test_fast_maps_match_eigdecomp():
    k, S, obj = _phantom()
    kw = dict(acs_size=(24, 16), kernel_size=4, thresh_eig=0.0, return_lam=True)
    m0, l0 = espirit(k, method="eigdecomp", **kw)
    m1, l1 = espirit(k, method="fast", **kw)
    assert m1.shape == m0.shape and l1.shape == l0.shape
    assert float((l1 - l0).abs().max()) < 1e-4
    inside = obj.abs()[None, None] > 0
    err = float(((m1 - m0).abs() * inside).max())
    assert err < 1e-3, err
    # both are the coil maps, up to the phase convention both fix the same way
    coh = ((m1.conj() * S).sum(1).abs() * inside[:, 0]).sum() / inside.sum()
    assert float(coh) > 0.98, float(coh)


def test_gram_subspace_matches_svd():
    """subspace="gram" (float64 eigh of A^H A on the CPU) gives the SVD's maps and lam: the kept
    subspace is the same, and G depends on the subspace only."""
    k, S, obj = _phantom(seed=4)
    kw = dict(acs_size=(24, 16), kernel_size=4, thresh_eig=0.0, return_lam=True)
    for meth in ("eigdecomp", "fast"):
        m0, l0 = espirit(k, method=meth, subspace="svd", **kw)
        m1, l1 = espirit(k, method=meth, subspace="gram", **kw)
        assert float((l1 - l0).abs().max()) < 1e-4, meth
        inside = obj.abs()[None, None] > 0
        assert float(((m1 - m0).abs() * inside).max()) < 1e-3, meth
    try:
        espirit(k, subspace="qr", **kw)
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown subspace must be refused")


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
