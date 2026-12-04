"""
Proximal operators for the unrolled networks, with subgradients.

PyTorch port of Sljiva's `src/networks/layers.jl` (Polynomial, SoftThreshold,
FenchelProx), the `GroupThreshold` half of `src/networks/group.jl`, and all of
`src/networks/mg_group.jl` (the closed-form subgradients d g).

Every prox here exposes the same three-method interface, which is what makes
the multigrid V-cycle possible:

    prox(z, sigma, cache)          ->  (z_new, cache)     the prox itself
    prox.subgradient(z, sigma, c)  ->  (g, cache)         an element of dg(z)
    prox.project_()                                        constraint projection

`cache` is an explicit dict threaded through a level's layers.  It replaces
Lux's `st` NamedTuple: it holds the group-attention adjacency Gamma so that a
level computes it once and reuses / blends it across its iterations, and it is
what lets the V-cycle's post-smoother inherit the pre-smoother's adjacency for
free (Julia: `V.listaB(..., ps.listaB, st_A)`).

On dg
-----
The generic subgradient is the gradient of the Moreau envelope,

    dg(z) = z - prox_g(z),

which is exactly lambda * sign(z) outside the shrinkage region and 0 inside it
for the l1 case -- correct support, correct direction, bounded everywhere.  It
costs one extra prox evaluation and needs no new code per prox.

`GroupThreshold` overrides it with the rigorous chain rule through
Walpha / Gamma / Wbeta (mg_group.jl, "Rigorous"), and also offers the cheap
envelope approximation ("Simple") and the Moreau fallback.
"""

from __future__ import annotations

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from models.base import project_once

from models.circulant_attention import Circulant, circ_adjacency, _abs2
from models.circulant_flex import (FLEX_SIMS, SIM_ABS, FlexAdjacency,
                                   PointwiseAdjacency, get_block_mask)
from models.circulant_triton import HAVE_TRITON, TritonAdjacency
from models.circulant_window import WindowAdjacency
import models.clip_triton as clip_triton
from models.clip_triton import (clip_modulus, prox_planar, prox_planar_grad,
                                scale_planar, scale_planar_grad)
from models.components import to_complex, to_planar

TRITON_SIMS = ("pidistance", "pidot")

EPS = 1e-8
# GroupThreshold's W_theta / W_phi init: "randn" = N(0, 1) entries, Sljiva's (the default since
# 2026-11-25); "torch" = nn.Conv2d's default, what every run trained before that started from.
QK_INITS = ("randn", "torch")


# ===========================================================================
#  noise-level bookkeeping
# ===========================================================================
def as_noise_map(sigma, ref):
    """Normalise `sigma` to a real tensor broadcastable against (B, C, H, W).

    Accepts None, a python float, a 0-d tensor, a (B,) vector, a (B,1,1,1)
    per-image level, or a full (B,1,H,W) noise map.
    """
    rdtype = ref.real.dtype if torch.is_complex(ref) else ref.dtype
    if sigma is None:
        sigma = 0.0
    if not torch.is_tensor(sigma):
        return torch.as_tensor(float(sigma), device=ref.device, dtype=rdtype).view(1, 1, 1, 1)
    sigma = sigma.to(device=ref.device, dtype=rdtype)
    if sigma.dim() == 0:
        return sigma.view(1, 1, 1, 1)
    if sigma.dim() == 1:                       # (B,) -> per-image scalar
        return sigma.view(-1, 1, 1, 1)
    while sigma.dim() < 4:
        sigma = sigma.unsqueeze(-1)
    return sigma


def resize_noise(sigma, size):
    """Resample a spatial noise map onto a `size = (H, W)` grid (no-op if flat)."""
    if not torch.is_tensor(sigma) or sigma.dim() != 4:
        return sigma
    if sigma.shape[-2:] == tuple(size) or (sigma.shape[-1] == 1 and sigma.shape[-2] == 1):
        return sigma
    return F.interpolate(sigma, size=tuple(size), mode="bilinear", align_corners=False)


# ===========================================================================
#  Polynomial -- noise-adaptive, per-channel scalar field
# ===========================================================================
class Polynomial(nn.Module):
    """`f(sigma) = sum_d w_d sigma^d`, one coefficient vector per channel.

    Weight is stored (degrees+1, channels) and evaluated by Horner's rule, the
    same as Julia's `tensor_evalpoly`.  `degrees=0` is the common case and
    short-circuits to a constant, so no sigma is even required.
    """

    def __init__(self, channels, degrees=0, tau0=1e-2):
        super().__init__()
        self.channels, self.degrees = int(channels), int(degrees)
        w = torch.zeros(self.degrees + 1, self.channels)
        w[0] = float(tau0)
        self.weight = nn.Parameter(w)

    def forward(self, sigma=None, ref=None):
        w = self.weight
        if self.degrees == 0:
            return w[0].view(1, -1, 1, 1)
        s = as_noise_map(sigma, w if ref is None else ref)
        y = w[self.degrees].view(1, -1, 1, 1) * torch.ones_like(s)
        for i in range(self.degrees - 1, -1, -1):
            y = y * s + w[i].view(1, -1, 1, 1)
        return y

    @torch.no_grad()
    def project_(self, lo=0.0, hi=None):
        self.weight.clamp_(min=lo, max=hi)

    def extra_repr(self):
        return f"channels={self.channels}, degrees={self.degrees}"


# ===========================================================================
#  real-weight pixel-wise (1x1) transforms, complex-safe, group-aware
# ===========================================================================
class PixelConv(nn.Module):
    """1x1 convolution with REAL weights applied to a possibly-complex input.

    A real matrix W acting on a complex feature map is fully realisable as
    `W Re(z) + i W Im(z)`; keeping W real matches the paper's
    W_theta, W_phi, W_alpha in R^{Mh x M} and halves the parameter count.

    `transpose_apply` gives W^T (cout -> cin) using the *same* parameter -- the
    trick mg_group.jl uses to get W_alpha^T without a second weight
    ("apply the Wbeta ConvTranspose with Walpha's params").
    """

    def __init__(self, cin, cout, groups=1, bias=False):
        super().__init__()
        self.cin, self.cout, self.groups = int(cin), int(cout), int(groups)
        self.conv = nn.Conv2d(cin, cout, 1, bias=bias, groups=groups)

    @property
    def weight(self):
        return self.conv.weight            # (cout, cin // groups, 1, 1)

    @staticmethod
    def _planar(x, c):
        """`x` is a complex map of `c` channels in PLANAR form: real, with
        `[re; im]` stacked on the channel axis (the planar state of
        `MGLPDSNet.PLANAR_STATE`). A real input never has 2c channels -- the
        conv would reject it -- so the channel count identifies it."""
        return not torch.is_complex(x) and x.dim() == 4 and x.shape[1] == 2 * c

    def forward(self, x):
        if torch.is_complex(x):
            return torch.complex(self.conv(x.real), self.conv(x.imag))
        if self._planar(x, self.cin):
            # W applies to each half: (B, 2 cin, H, W) IS (2B, cin, H, W), so
            # both halves go through ONE conv with no copy on either side.
            B, _, H, W = x.shape
            return self.conv(x.reshape(2 * B, self.cin, H, W)).reshape(
                B, 2 * self.cout, H, W)
        return self.conv(x)

    def transpose_apply(self, x):
        w = self.conv.weight
        if torch.is_complex(x):
            return torch.complex(F.conv_transpose2d(x.real, w, groups=self.groups),
                                 F.conv_transpose2d(x.imag, w, groups=self.groups))
        if self._planar(x, self.cout):
            B, _, H, W = x.shape
            return F.conv_transpose2d(x.reshape(2 * B, self.cout, H, W), w,
                                      groups=self.groups).reshape(B, 2 * self.cin, H, W)
        return F.conv_transpose2d(x, w, groups=self.groups)


class ComplexPixelConv(PixelConv):
    """1x1 complex-LINEAR map W = W_r + i W_i on a complex code (the DualCDL repo's `cproj`, its
    LGGS-style complex projections; 2026-12-03). `conv.weight` is W_r, `weight_imag` W_i, which
    starts at ZERO, so an untrained ComplexPixelConv is the PixelConv with the same W_r:

        W z = (W_r Re z - W_i Im z) + i (W_r Im z + W_i Re z)

    Unlike PixelConv's real W it can rotate phase between channels. Complex and planar codes
    (one conv each); a real code is refused. One group only (nheads 1). No transpose_apply: it
    serves W_theta, W_phi, W_alpha, never W_beta (which stays real and non-negative)."""

    def __init__(self, cin, cout, groups=1, bias=False):
        if int(groups) != 1:
            raise ValueError("a complex-linear 1x1 takes one group (nheads 1)")
        super().__init__(cin, cout, groups=1, bias=bias)
        self.weight_imag = nn.Parameter(torch.zeros_like(self.conv.weight))

    def forward(self, x):
        Wr, Wi = self.conv.weight, self.weight_imag
        if torch.is_complex(x):
            # all four real products from ONE conv: the halves on the batch axis, W_r and W_i on
            # the output axis
            B, n = x.shape[0], self.cout
            o = F.conv2d(torch.cat([x.real, x.imag], 0), torch.cat([Wr, Wi], 0))
            return torch.complex(o[:B, :n] - o[B:, n:], o[B:, :n] + o[:B, n:])
        if self._planar(x, self.cin):
            # the real block [[W_r, -W_i], [W_i, W_r]] on [re; im]: the planar output directly
            Wb = torch.cat([torch.cat([Wr, -Wi], 1), torch.cat([Wi, Wr], 1)], 0)
            return F.conv2d(x, Wb)
        raise TypeError("a complex-linear 1x1 needs a complex (or planar) code, got a real one")

    def transpose_apply(self, x):
        raise NotImplementedError("ComplexPixelConv has no transpose: W_beta stays a PixelConv")


# ===========================================================================
#  Soft thresholding
# ===========================================================================
def soft_threshold(x, t):
    """`sgn(x) relu(|x| - t)`; correct for complex x (sgn = x / |x|)."""
    return torch.sgn(x) * F.relu(x.abs() - t)


class SoftThreshold(nn.Module):
    """Elementwise prox of `tau(sigma) ||z||_1`, tau per-channel and >= 0."""

    # Guards the division in `fenchel`; see its docstring for why the value at
    # z = 0 is exact regardless.
    fenchel_eps = 1e-12

    # Route `fenchel` through the fused Triton kernel when it applies -- CUDA,
    # complex64, contiguous, no autograd graph (see models/clip_triton.py).
    # Class-level so it can be flipped globally, matching `FenchelProx.DIRECT`
    # and `_GaussConvNd.INPLACE_COMBINE`: a kill switch, and what an A/B run
    # toggles to measure what it is worth.
    FUSED = True

    # A PLANAR code is real, so its prox has a hand-written backward and the
    # fused kernel serves TRAINING as well (`prox_planar_grad`: one kernel
    # forward, one backward, in place of the eager chain and its autograd
    # graph). Only consulted when `FUSED` is on; off, a planar code under
    # autograd runs the eager chain as before 2026-10-08.
    FUSED_GRAD = True

    def __init__(self, channels, tau0=1e-2, degrees=0):
        super().__init__()
        self.tau = Polynomial(channels, degrees=degrees, tau0=tau0)
        self.channels = channels

    def threshold(self, z, sigma):
        return self.tau(sigma, ref=z)

    # -- planar state -------------------------------------------------------
    def _is_planar_state(self, z):
        """`z` is a complex code in planar form: real, with `[re; im]` stacked
        on the channel axis (twice this prox's channel count)."""
        return (not torch.is_complex(z) and z.dim() == 4
                and z.shape[1] == 2 * self.channels)

    def _planar_prox(self, z, sigma, dual):
        """The clip (`dual`) or the shrink of a planar code.

        One fused kernel wherever that is expressible (models/clip_triton.py)
        -- with a hand-written backward under autograd -- and the eager chain
        of `_planar_scale` everywhere else.
        """
        t = self.threshold(z, sigma)                          # (., M, ., .)
        if self.FUSED:
            if not torch.is_grad_enabled():
                out = prox_planar(z, t, self.fenchel_eps, dual)
            elif self.FUSED_GRAD:
                out = prox_planar_grad(z, t, self.fenchel_eps, dual)
            else:
                out = None
            if out is not None:
                return out
        pairs, scale = self._planar_scale(z, t, dual)
        return (pairs * scale).reshape(z.shape)

    def _planar_scale(self, z, t, dual):
        """`(pairs, scale)`: `z` viewed as (B, 2, M, H, W) and the real factor
        both halves of each pair are multiplied by, for the threshold `t`.

        The modulus couples channel m with channel m + M, exactly as `abs()`
        couples the two halves of a complex number; everything else is the
        complex formula unchanged:

            dual   (clip)        min(1, t / |z|)
            primal (shrink)      relu(1 - t / |z|)
        """
        B, C2, H, W = z.shape
        pairs = z.reshape(B, 2, C2 // 2, H, W)
        re, im = pairs[:, 0], pairs[:, 1]
        if torch.is_grad_enabled():
            # max(|z|, eps) as sqrt(max(re^2 + im^2, eps^2)): the clamp sits
            # BEFORE the square root, so the gradient at z = 0 is 0 rather than
            # the 0/0 `hypot` (and `sqrt`) give there -- and a zero-padded
            # border puts exact zeros in every embedded batch.
            eps2 = self.fenchel_eps * self.fenchel_eps
            a = torch.addcmul(im * im, re, re).clamp_min(eps2).sqrt()
        else:
            # what `abs()` does to a complex tensor: one kernel, two reads and
            # a write. (`linalg.vector_norm` over the pair axis is the same
            # number and ~20x slower on a CPU.)
            a = torch.hypot(re, im).clamp_min(self.fenchel_eps)
        scale = (t / a).clamp_max(1.0) if dual else F.relu(1.0 - t / a)
        return pairs, scale.unsqueeze(1)                      # (B, 1, M, H, W)

    def forward(self, z, sigma=None, cache=None):
        if self._is_planar_state(z):
            return self._planar_prox(z, sigma, dual=False), cache
        return soft_threshold(z, self.threshold(z, sigma)), cache

    def fenchel(self, z, sigma=None, cache=None):
        """`prox_{g*}(z) = z - ST(z, t)`, formed DIRECTLY rather than by
        subtraction.

            z - sgn(z) relu(|z| - t)  ==  z * min(1, t / |z|)

        because `prox_g` shrinks the modulus to `relu(|z| - t)` and leaves the
        phase alone, so the conjugate keeps the phase and clips the modulus at
        `t`. Same answer, fewer passes over an M-channel tensor: the left form
        is abs, sgn (itself abs + div), sub, relu, mul, sub; the right is abs,
        div, clamp, mul. Elementwise is ~46% of this model's runtime and this
        runs once per LPDS sweep, 84 times per forward.

        `clamp_min` on the modulus keeps `t / |z|` finite at z = 0. The value
        there is unaffected: `|z| <= t` means `prox_g(z) = 0`, so the conjugate
        returns `z` -- and `min(1, t/eps) = 1` gives exactly that.

        Even in that form it is four kernels and ~12 passes over the latent for
        a map whose irreducible traffic is one read and one write.  `FUSED`
        routes it to a single Triton kernel (`models/clip_triton.py`) wherever
        that is expressible. For a COMPLEX code that is forward only: under
        autograd, and on CPU, the chain below runs unchanged. A PLANAR code
        has a kernel for the backward too (`FUSED_GRAD`, `_planar_prox`).
        """
        if self._is_planar_state(z):
            return self._planar_prox(z, sigma, dual=True), cache
        t = self.threshold(z, sigma)
        if self.FUSED and not torch.is_grad_enabled():
            out = clip_modulus(z, t, self.fenchel_eps)
            if out is not None:
                return out, cache
        a = z.abs().clamp_min(self.fenchel_eps)
        return z * (t / a).clamp_max(1.0), cache

    def subgradient(self, z, sigma=None, cache=None):
        # Moreau: z - ST(z, t) = sgn(z) min(|z|, t) -- exact and cheap.
        zt, cache = self.forward(z, sigma, cache)
        return z - zt, cache

    def normal_cone(self, z, w, sigma=None, tol=1e-4):
        """`Pi_{N_C(z)}(w)`: `w` projected onto the normal cone of the DUAL set
        `C = {|z_k| <= t_k}` at `z` -- the element of `dg*(z)` closest to `w`.

        Entries strictly inside (`|z| < (1 - tol) t`) have the cone `{0}`; on
        (or past) the boundary it is the ray along `z / |z|`, so the projection
        keeps the outward part of `w` along it: `relu(Re(conj(u) w)) u`. That
        is the subgradient selection that makes the dual gradient
        `Aw - v` vanish at a fixed point `z = clip(z + Aw)` on BOTH sides of
        the boundary. Past the boundary `dg*` is empty; the ray is the natural
        extension, and is where option B's coherence ends (models/mg_lpds.py).
        Real, complex and planar codes; the modulus pairs `[re; im]` as the
        clip does.
        """
        t = self.threshold(z, sigma)
        eps = self.fenchel_eps
        if self._is_planar_state(z):
            B, C2, H, W = z.shape
            zp, wp = z.reshape(B, 2, C2 // 2, H, W), w.reshape(B, 2, C2 // 2, H, W)
            a = (zp * zp).sum(1).clamp_min(eps * eps).sqrt()
            s = (zp * wp).sum(1) / a
            k = ((a >= (1 - tol) * t).to(z.dtype) * F.relu(s) / a).unsqueeze(1)
            return (zp * k).reshape(z.shape)
        a = z.abs().clamp_min(eps)
        s = ((z.conj() * w).real if torch.is_complex(z) else z * w) / a
        return z * ((a >= (1 - tol) * t).to(a.dtype) * F.relu(s) / a)

    @torch.no_grad()
    def project_(self):
        self.tau.project_(lo=0.0)


# ===========================================================================
#  Group thresholding (GroupCDL Eq. 11) + its subgradients
# ===========================================================================
class GroupThreshold(nn.Module):
    """Learned group-sparse thresholding with a circulant nonlocal adjacency.

        xi = W_beta sqrt( (I (x) Gamma) (W_alpha z)^2 )
        GT(z) = z * relu(1 - tau / xi)

    Gamma is built from a windowed similarity of `q = W_theta z`, `k = W_phi z`
    (each scaled by a learned, noise-adaptive rho), row-softmaxed, and blended
    with the previous adjacency every `dK` layers -- Alg. 4 of the GroupCDL
    paper, matching `group.jl`.

    Two backends, both exposing `.apply(x, transpose=)`:

    * `gather` -- materialises the (B, Q, K) window values as a `Circulant`.
      Exact, complex-capable, differentiable on CPU, and supports the convex
      adjacency blend of Alg. 4.  Memory is O(B Mh Q W^2), which at W=35 on a
      full-resolution latent is gigabytes.
    * `flex`   -- `FlexAdjacency`, fused, nothing of size (B, Q, K) allocated.
      This is what makes a realistic window tractable.  Real-valued queries and
      keys only (complex ones are stacked as [Re; Im], which leaves distance and
      realdot similarities unchanged), no adjacency blend, and torch's
      FlexAttention has no CPU backward -- so it trains on GPU only.

    Multi-head: `gather` folds the head axis into the batch axis so the
    single-head `Circulant` machinery is reused verbatim; `flex` carries heads
    natively.
    """

    # Fuse the planar prox's envelope chain around the attention
    # (`_fused_envelope`). Same map; each kernel is checked against the torch
    # formula on first use and disabled with a warning if it disagrees. Class-
    # level like `SoftThreshold.FUSED`; `IMMAP_GROUP_FUSED=0` turns it off for
    # a whole run.
    FUSED_CHAIN = os.environ.get("IMMAP_GROUP_FUSED", "1") != "0"

    def __init__(self, M, Mh=None, nheads=1, window=15, tau0=1e-3, degrees=0,
                 gamma0=0.8, gamma_degrees=0, rho0=1.0, rho_degrees=0,
                 rho_inv=True, sim_fun="distance", dK=1,
                 init_strategy="spectral_norm", subgrad_mode="rigorous",
                 attn_backend="gather", flex_block_size=128, flex_compile_mask=None,
                 triton_block_m=64, eps=EPS, qk_init="randn", anchor=0.0, complex_proj=False,
                 **_ignored):
        super().__init__()
        # anchor c > 0 (DualCDL's group.py, 2026-12-03): xi~ = max(xi, c |z|) per atom, so the group
        # clip keeps |prox*(z)| <= tau / c whatever the similarity does (it loses the elementwise
        # box when Gamma puts little weight on the pixel itself). 0 (the default): xi unchanged.
        if not 0.0 <= float(anchor) <= 1.0:
            raise ValueError(f"anchor must be in [0, 1], got {anchor}")
        self.anchor = float(anchor)
        if qk_init not in QK_INITS:
            raise ValueError(f"qk_init must be one of {QK_INITS}, got {qk_init!r}")
        self.qk_init = qk_init
        self.M, self.Mh = int(M), (None if Mh is None else int(Mh))
        self.nheads, self.window, self.dK = int(nheads), int(window), max(int(dK), 1)
        self.sim_fun, self.rho_inv, self.eps = sim_fun, bool(rho_inv), float(eps)
        self.subgrad_mode = subgrad_mode
        assert self.window % 2 == 1, "window side must be odd"

        assert attn_backend in ("gather", "flex", "triton")
        self.attn_backend = attn_backend
        self.flex_block_size = int(flex_block_size)
        self.flex_compile_mask = flex_compile_mask
        # Query-block size for the triton kernel. Changes only the tiling and
        # the order of the softmax reduction, never the result in exact
        # arithmetic -- which makes it the handle for measuring how much of a
        # backend-vs-backend gap is just fp32 non-associativity.
        self.triton_block_m = int(triton_block_m)
        self._flex_fn = None          # set by compile_flex()
        if attn_backend == "flex" and sim_fun not in FLEX_SIMS:
            raise ValueError(
                f"FlexAttention cannot fuse sim_fun={sim_fun!r}; expected one "
                f"of {FLEX_SIMS}")
        if attn_backend == "triton":
            # The triton kernel exists FOR the phase-invariant similarities --
            # the ones flex cannot carry on complex features. Anything else is
            # cheaper on flex, so point the config there rather than running a
            # hand-written kernel for no reason.
            if sim_fun not in TRITON_SIMS:
                raise ValueError(
                    f"attn_backend='triton' implements {TRITON_SIMS}; "
                    f"sim_fun={sim_fun!r} is faster on attn_backend='flex'")
            if not HAVE_TRITON:
                raise RuntimeError(
                    "attn_backend='triton' but triton is not importable. It "
                    "ships with PyTorch's Linux CUDA wheels; on this machine "
                    "use 'gather' (exact, slow) or 'flex' with "
                    "sim_fun='distance'.")

        self.grouped = self.Mh is not None
        # complex_proj (the DualCDL repo's cproj, 2026-12-03): W_theta, W_phi, W_alpha complex-
        # LINEAR (ComplexPixelConv, imaginary parts from 0, so the untrained prox is the real one);
        # W_beta stays real and non-negative. Complex codes, one head.
        self.complex_proj = bool(complex_proj)
        if self.complex_proj and not (self.grouped and int(nheads) == 1):
            raise ValueError("complex_proj: a grouped prox (Mh set) with nheads 1")
        if self.grouped:
            assert M % nheads == 0 and self.Mh % nheads == 0, \
                "M and Mh must both be divisible by nheads"
            proj = ComplexPixelConv if self.complex_proj else PixelConv
            self.Wtheta = proj(M, self.Mh, groups=nheads)
            self.Wphi = proj(M, self.Mh, groups=nheads)
            self.Walpha = proj(M, self.Mh, groups=nheads)
            # W_beta maps Mh -> M but is STORED with W_alpha's (M -> Mh) shape
            # and applied transposed, exactly as Lux's
            # `ConvTranspose((1,1), Mh=>M; groups=h)` does.  Same shape is what
            # lets `_init_alpha_beta` seed W_beta from W_alpha, and what lets
            # the widening helper treat all four transforms identically.
            self.Wbeta = PixelConv(M, self.Mh, groups=nheads)
            self._init_alpha_beta(init_strategy)
            with torch.no_grad():
                if qk_init == "randn":
                    # Sljiva's init (2026-11-25): every LPDS / LISTA / MG layer hands its filter
                    # init, `randnC32` (complex) or `Lux.randn32`, down to NonLocalSimilarity's
                    # W_theta / W_phi convs -- unit-variance entries. Ours stay REAL (the paper's
                    # W in R^{Mh x M}); a real N(0, 1) gives the same E|W z|^2 = (M / h) E|z|^2 as
                    # their complex one. torch's Conv2d default (U(+-1/sqrt(M/h)), E w^2 = 1/(3M/h))
                    # started the similarities ~3 M/h (~500x at M = 169) smaller: near-uniform
                    # attention, so the guide branch began as a blur over its window.
                    self.Wtheta.weight.normal_(0.0, 1.0)
                self.Wphi.weight.copy_(self.Wtheta.weight)    # tie W_phi = W_theta at init
        else:
            self.Wtheta = self.Wphi = self.Walpha = self.Wbeta = None

        self.tau = Polynomial(M, degrees=degrees, tau0=tau0)
        self.gamma = Polynomial(nheads, degrees=gamma_degrees, tau0=gamma0)
        self.rho = Polynomial(self.Mh if self.grouped else M,
                              degrees=rho_degrees, tau0=rho0)

    # -- initialisation -----------------------------------------------------
    @torch.no_grad()
    def _init_alpha_beta(self, strategy):
        """Per-head init of (W_alpha, W_beta); ports `_init_*!` from group.jl.

        `semi_orthogonal` : each head's block has orthonormal columns and
            W_beta = |W_alpha|, so W_beta is already non-negative and the first
            `project_()` does not zero half its entries.
        `spectral_norm`   : uniform draw, per-head operator-norm normalisation,
            W_beta = W_alpha (the original recipe -- keeps the known clamp
            pathology, kept for checkpoint compatibility).
        """
        W = self.Walpha.weight                       # (Mh, M // h, 1, 1)
        Mh_h = self.Mh // self.nheads
        if strategy == "semi_orthogonal":
            M_h = self.M // self.nheads
            for h in range(self.nheads):
                blk = torch.linalg.qr(torch.randn(M_h, Mh_h, dtype=W.dtype))[0]
                W[h * Mh_h:(h + 1) * Mh_h, :, 0, 0] = blk[:, :Mh_h].t()
            self.Wbeta.weight.copy_(W.abs())
        elif strategy == "spectral_norm":
            W.uniform_(0.0, 1.0)
            for h in range(self.nheads):
                blk = W[h * Mh_h:(h + 1) * Mh_h, :, 0, 0]
                blk /= torch.linalg.matrix_norm(blk, ord=2) + EPS
            self.Wbeta.weight.copy_(W)
        else:
            raise ValueError(f"unknown init_strategy '{strategy}'")

    # -- head <-> batch folding --------------------------------------------
    def _to_heads(self, x):
        B, C, H, W = x.shape
        return x.reshape(B * self.nheads, C // self.nheads, H, W)

    def _from_heads(self, x, B):
        _, Ch, H, W = x.shape
        return x.reshape(B, Ch * self.nheads, H, W)

    def beta_apply(self, x):
        """`W_beta x`: Mh -> M, the transpose of the stored (M -> Mh) weight."""
        return self.Wbeta.transpose_apply(x)

    def apply_gamma(self, Gamma, x, transpose=False):
        """`(I (x) Gamma) x` channel-wise, complex-safe, head-aware."""
        if isinstance(Gamma, PointwiseAdjacency):
            return x                                       # one neighbour: Gamma = I
        if isinstance(Gamma, (FlexAdjacency, TritonAdjacency, WindowAdjacency)):
            if torch.is_complex(x):
                raise TypeError(
                    f"the {self.attn_backend} backend applies Gamma to real "
                    f"values only; use attn_backend='gather'")
            return Gamma.apply(x, transpose=transpose)     # heads handled inside
        B = x.shape[0]
        xh = self._to_heads(x)
        if torch.is_complex(xh):
            out = torch.complex(Gamma.apply(xh.real, transpose=transpose),
                                Gamma.apply(xh.imag, transpose=transpose))
        else:
            out = Gamma.apply(xh, transpose=transpose)
        return self._from_heads(out, B)

    # -- flex plumbing ------------------------------------------------------
    def _stack_ri(self, x):
        """complex (B, C, H, W) -> real (B, 2C, H, W), keeping heads contiguous.

        `Re(q^H k)` and `||k||^2` are both preserved by [Re; Im] stacking, so
        the distance and realdot similarities are unchanged.
        """
        if not torch.is_complex(x):
            return x
        B, C, H, W = x.shape
        xr = x.reshape(B, self.nheads, C // self.nheads, H, W)
        return torch.cat([xr.real, xr.imag], dim=2).reshape(B, 2 * C, H, W)

    # -- planar state -------------------------------------------------------
    def _is_planar_state(self, z):
        """`z` is a complex code in planar form: real, `[re; im]` stacked on
        the channel axis (twice this prox's channel count)."""
        return (not torch.is_complex(z) and z.dim() == 4
                and z.shape[1] == 2 * self.M)

    def _heads_ri(self, x):
        """A PLANAR map `[re; im]` in `_stack_ri`'s layout, `[re_h; im_h]` per
        head -- what `_stack_ri` returns for the same map held complex. With
        one head the two layouts are the same tensor."""
        if self.nheads == 1:
            return x
        B, C2, H, W = x.shape
        return x.reshape(B, 2, self.nheads, C2 // (2 * self.nheads), H, W) \
                .transpose(1, 2).reshape(B, C2, H, W)

    @staticmethod
    def _abs2_planar(x):
        """`|x|^2` of a planar map: channel m pairs with channel m + C."""
        # A square and a sum over the PAIR axis, not `re*re + im*im` on two selected halves:
        # the backward of a select zero-fills a full-size gradient for each half and then adds
        # the two, which in an LGGS training step was the largest single cost of the backward
        # (profiled, L40S). The backward of this sum is a broadcast.
        B, C2, H, W = x.shape
        return (x * x).reshape(B, 2, C2 // 2, H, W).sum(dim=1)

    def _fused_envelope(self, za, Gamma):
        """`sqrt(Gamma |za|^2 + eps)` through the fused chain, or None.

        The attention takes its values channels-last and returns them so; done
        eagerly, the squared modulus before it and the square root after it
        each come with a layout copy, and a backward of ~10 kernels for the
        modulus alone (autograd fills and copies a whole map for every half it
        selects). `clip_triton.planar_envelope` does each side as one kernel
        that changes the layout as it computes, with a hand-written backward.
        The attention call and both 1x1 transforms are untouched.

        Taken for one head on the flex backend, where the kernels run. None --
        and the eager line in `_planar_prox` -- for anything else.
        """
        if not (GroupThreshold.FUSED_CHAIN and SoftThreshold.FUSED
                and self.nheads == 1):
            return None
        grad = torch.is_grad_enabled()
        if grad and not SoftThreshold.FUSED_GRAD:
            return None
        if isinstance(Gamma, FlexAdjacency):
            apply_seq = Gamma.apply_seq
        elif clip_triton.EMULATE:
            # Tests only: any backend, through its image-layout apply, so the
            # chain's Functions and this wiring run on the CPU dev box.
            def apply_seq(v):
                B, _, S, C = v.shape
                img = v.reshape(B, S, C).transpose(1, 2).reshape(B, C, *za.shape[-2:])
                out = self.apply_gamma(Gamma, img)
                return out.reshape(B, C, S).transpose(1, 2).reshape(B, 1, S, C)
        else:
            return None
        return clip_triton.planar_envelope(za, apply_seq, self.eps, grad=grad)

    def _planar_prox(self, z, sigma, cache, dual):
        """The group shrink, or the group clip (`dual`), of a PLANAR code.

        The same map as the complex path, step for step: the transforms are
        real and act on each half; the envelope `xi` depends on the code only
        through `|W_alpha z|^2`, which pairs the halves; and the result is
        both halves scaled by one real factor,

            shrink   z * relu(1 - tau / (xi + eps))
            clip     z * min(1, tau / (xi + eps))         (= z - shrink)

        That last step is one fused kernel wherever it is expressible, with a
        hand-written backward under autograd (models/clip_triton.py; the
        switches are `SoftThreshold.FUSED` / `FUSED_GRAD`).
        """
        tau = self.tau(sigma, ref=z)
        Gamma, cache = self.gamma_of(z, sigma, cache)
        za = self.Walpha(z) if self.grouped else z
        xi_a = self._fused_envelope(za, Gamma)
        if xi_a is None:
            xi_a = torch.sqrt(self.apply_gamma(Gamma, self._abs2_planar(za)) + self.eps)
        xi = self.beta_apply(xi_a) if self.grouped else xi_a
        return self._scale_planar_code(z, xi, tau, dual), cache       # the anchor applied there

    def _scale_planar_code(self, z, xi, tau, dual):
        """`z * relu(1 - q)` (shrink) or `z * min(1, q)` (clip), q = tau / (xi~ + eps), on a
        PLANAR code: one fused kernel where expressible (models/clip_triton.py), else eager.
        Shared with the guided prox's planar path. `xi` is the envelope BEFORE the anchor:
        xi~ = max(xi, anchor |z|) (`_anchored`) is formed here, inside the fused kernel
        (which reads z anyway) or eagerly -- as four extra passes over the code per layer it
        cost lggs_dualcdl 35% of its step (scripts/bench_vs_dualcdl.py ablate)."""
        anchor = float(getattr(self, "anchor", 0.0) or 0.0)
        if SoftThreshold.FUSED:
            if not torch.is_grad_enabled():
                out = scale_planar(z, xi, tau, self.eps, dual, anchor=anchor)
            elif SoftThreshold.FUSED_GRAD:
                out = scale_planar_grad(z, xi, tau, self.eps, dual, anchor=anchor)
            else:
                out = None
            if out is not None:
                return out
        xi = self._anchored(xi, z)
        q = tau / (xi + self.eps)
        s = q.clamp_max(1.0) if dual else F.relu(1.0 - q)
        B, C2, H, W = z.shape
        return (z.reshape(B, 2, C2 // 2, H, W) * s.unsqueeze(1)).reshape(z.shape)

    def fenchel(self, z, sigma=None, cache=None):
        """`prox_{g*}(z) = z - prox_g(z)`. Formed directly for a planar code
        (the group clip above); for a complex or real one it is the literal
        subtraction `FenchelProx` always did, through `forward`, unchanged."""
        if self._is_planar_state(z):
            return self._planar_prox(z, sigma, cache, dual=True)
        zt, cache = self.forward(z, sigma=sigma, cache=cache)
        return z - zt, cache

    def _flex_block_mask(self, ref, win=None):
        """The BlockMask for this grid and window (`win=None`: the self window).

        Memoised process-wide by `get_block_mask`, NOT per module: an unrolled
        network has one prox per layer per level, every one of them wants the
        same mask for a given grid, and building it torch.compiles.  A 3-level
        MG-GroupCDL ends up with one mask per level instead of one per prox.
        """
        H, W = ref.shape[-2], ref.shape[-1]
        return get_block_mask(H, W, self.window if win is None else int(win),
                              ref.device, circular=True,
                              BLOCK_SIZE=self.flex_block_size,
                              compile=self.flex_compile_mask)

    def compile_flex(self):
        """torch.compile the fused kernel (call once, after moving to device)."""
        from torch.nn.attention.flex_attention import flex_attention
        self._flex_fn = torch.compile(flex_attention, dynamic=None)
        return self

    # -- adjacency ----------------------------------------------------------
    def _scaled_qk(self, z, sigma):
        # Ungrouped (Mh=None) keeps the query/key as z itself -- the Lux
        # `NoOpLayer` branch of `GroupThreshold`.  The adjacency is still built.
        q = self.Wtheta(z) if self.grouped else z
        k = self.Wphi(z) if self.grouped else z
        rho = self.rho(sigma, ref=z)
        sq = torch.sqrt(rho + self.eps)
        if sq.shape[1] > 1 and q.shape[1] == 2 * sq.shape[1]:
            sq = torch.cat((sq, sq), dim=1)        # planar q, k: one rho per PAIR
        if self.rho_inv:
            return q / sq, k / sq
        return q * sq, k * sq

    def _build_gamma(self, z, sigma):
        q, k = self._scaled_qk(z, sigma)
        # PLANAR state: q and k arrive as [re; im]. flex wants exactly that
        # (per head); the other two backends take the complex features, and at
        # Mh channels re-interleaving them is cheap.
        planar = self._is_planar_state(z)
        if planar and self.attn_backend != "flex":
            q, k = to_complex(q), to_complex(k)
        if self.attn_backend == "triton":
            # Complex q/k are the point of this backend: it accumulates BOTH
            # Re<q,k> and Im<q,k> so |<q,k>| is available, which no score_mod
            # can reach. Real q/k work too (im is compiled out).
            # NOTE: deliberately NOT eps=self.eps. `self.eps` (1e-8) guards
            # `xi_a + eps` and `1/(xi_a + eps)`; inside the similarity's modulus
            # it is a systematic bias on every score, worth ~1e-6 of relative
            # error in Gamma. The kernel's own SIM_EPS is 1e-30 -- see the
            # comment on it in models/circulant_triton.py.
            return TritonAdjacency(q, k, self.window, sim=self.sim_fun,
                                   heads=self.nheads,
                                   block_m=self.triton_block_m)
        if self.attn_backend == "flex":
            # The pi- (phase-invariant) similarities need |<q,k>|. For REAL
            # features that is |q.k|, a pointwise function of the score, so the
            # fusion is exact. For COMPLEX ones the stacked score is only
            # Re<q,k>; recovering the modulus needs Im<q,k> as well, a second
            # bilinear form that a score_mod cannot see. Fail here rather than
            # silently attending on the wrong similarity.
            if self.sim_fun in SIM_ABS and (q.is_complex() or planar):
                raise ValueError(
                    f"sim_fun={self.sim_fun!r} needs |<q,k>|, which "
                    f"FlexAttention cannot form for COMPLEX features: its "
                    f"score is one bilinear form (Re<q,k>) and the modulus "
                    f"needs two. Options: attn_backend='gather' (exact, "
                    f"materialises the window), or sim_fun='distance' with "
                    f"flex (fused, drops phase invariance). Real-valued "
                    f"models can use {self.sim_fun!r} with flex directly.")
            if planar:
                q, k = self._heads_ri(q), self._heads_ri(k)
            else:
                q, k = self._stack_ri(q), self._stack_ri(k)
            return FlexAdjacency(q, k, self.window, sim=self.sim_fun,
                                 heads=self.nheads,
                                 block_mask=self._flex_block_mask(q),
                                 compiled=self._flex_fn)
        return circ_adjacency(self.sim_fun, self._to_heads(q), self._to_heads(k),
                              self.window)

    def gamma_of(self, z, sigma, cache):
        """Fetch / build / blend Gamma, mirroring `GroupThreshold`'s state logic.

        First call builds it; afterwards it is rebuilt every `dK` layers and
        simply reused in between.  On the gather backend the rebuild is a convex
        blend with the previous adjacency (Alg. 4); the flex backend has no
        materialised values to blend, so it re-caches the query/key pair
        outright -- the same trade `groupcdl.py` makes.
        """
        if cache is None:
            cache = {}
        G_prev = cache.get("Gamma")
        if G_prev is None:
            cache["Gamma"], cache["dupdate"] = self._build_gamma(z, sigma), 1
        elif cache.get("dupdate", 0) % self.dK == 0:
            G_new = self._build_gamma(z, sigma)
            if isinstance(G_new, (FlexAdjacency, TritonAdjacency)):
                # No materialised values to blend (Alg. 4's convex combination),
                # so the query/key pair is re-cached outright instead -- the
                # same trade the flex backend makes.
                cache["Gamma"] = G_new
            else:
                g = self.gamma(sigma, ref=z).reshape(-1)          # (nheads,)
                g = g.repeat(z.shape[0]).view(-1, 1, 1)           # (B*h, 1, 1)
                cache["Gamma"] = G_prev._like(
                    G_prev.values + g * (G_new.values - G_prev.values))
        cache["dupdate"] = (cache.get("dupdate", 0) + 1) % self.dK
        return cache["Gamma"], cache

    # -- prox ---------------------------------------------------------------
    def forward(self, z, sigma=None, cache=None):
        if self._is_planar_state(z):
            return self._planar_prox(z, sigma, cache, dual=False)
        tau = self.tau(sigma, ref=z)
        Gamma, cache = self.gamma_of(z, sigma, cache)
        za = self.Walpha(z) if self.grouped else z
        xi_a = torch.sqrt(self.apply_gamma(Gamma, _abs2(za)) + self.eps)
        xi = self._anchored(self.beta_apply(xi_a) if self.grouped else xi_a, z)
        return z * F.relu(1.0 - tau / (xi + self.eps)), cache

    def _anchored(self, xi, z):
        """`max(xi, anchor |z|)` per atom (`anchor` in __init__); xi itself at anchor 0. Complex,
        real and planar codes. The eps keeps the gradient finite at z = 0."""
        if not getattr(self, "anchor", 0.0):
            return xi
        a2 = self._abs2_planar(z) if self._is_planar_state(z) else _abs2(z)
        return torch.maximum(xi, self.anchor * torch.sqrt(a2 + self.eps))

    # -- subgradients (mg_group.jl) ----------------------------------------
    def subgradient(self, z, sigma=None, cache=None, mode=None):
        mode = mode or self.subgrad_mode
        if not self.grouped or mode == "moreau":
            zt, cache = self.forward(z, sigma, cache)
            return z - zt, cache
        if self._is_planar_state(z):
            # The closed forms below are written for a complex code. No LPDS
            # net reaches them (its V-cycle has no prox subgradient), so a
            # planar code just takes the complex path rather than a second copy.
            g, cache = self.subgradient(to_complex(z), sigma, cache, mode)
            return to_planar(g), cache
        if mode == "simple":
            return self._subgrad_simple(z, sigma, cache)
        if mode == "rigorous":
            return self._subgrad_rigorous(z, sigma, cache)
        raise ValueError(f"unknown subgradient mode '{mode}'")

    def _subgrad_simple(self, z, sigma, cache):
        """`dg(z) = lambda z / xi`, xi treated as a frozen envelope.

        Agrees with the true subgradient on support and direction and differs
        only in the relative per-pixel weighting; the learned step size alpha
        absorbs the discrepancy.  Half the cost of the rigorous form (no
        transposed attention).
        """
        Gamma, cache = self.gamma_of(z, sigma, cache)
        xi2a = self.apply_gamma(Gamma, self.Walpha(_abs2(z)))
        xi = torch.sqrt(self.beta_apply(xi2a) + self.eps)
        lam = self.tau(sigma, ref=z)
        return lam * z / (xi + self.eps), cache

    def _subgrad_rigorous(self, z, sigma, cache):
        """Exact gradient of the group energy, by the chain rule.

            g(z)  = tau^T W_beta sqrt( Gamma (W_alpha z)^2 )
            u     = W_alpha z ,   xi_a,j = sqrt( sum_k Gamma_jk |u_k|^2 )
            d/du_k  sum_j c_j xi_a,j  =  c . u_k . ( Gamma^T (1 / xi_a) )_k
            grad_z g = W_alpha^T [ c . u . Gamma^T (1 / xi_a) ] ,  c = W_beta^T tau

        Two deliberate departures from `mg_group.jl`'s "rigorous" branch:

        * it forms `Gamma^T ( c u / xi_a )`, which is not the derivative --
          u carries the *inner* index k while 1/xi_a carries the *outer*
          index j, so u does not commute through Gamma^T.  The two agree only
          when Gamma = I.  `tests/test_multigrid.py` checks this version
          against autograd on the energy itself.
        * `c` is `W_beta^T tau` rather than `(W_beta^T 1)` with tau applied
          after `W_alpha^T`.  These coincide for a channel-uniform tau, and
          only this form is right when tau varies per subband (the usual case,
          since tau is a per-channel polynomial in sigma).

        Cost is the same: one forward and one transposed adjacency apply.
        """
        Gamma, cache = self.gamma_of(z, sigma, cache)
        u = self.Walpha(z)                                     # (B, Mh, H, W)
        xi_a = torch.sqrt(self.apply_gamma(Gamma, _abs2(u)) + self.eps)
        c = self.Wbeta(self.tau(sigma, ref=z))                 # W_beta^T tau
        gt = self.apply_gamma(Gamma, 1.0 / (xi_a + self.eps), transpose=True)
        return self.Walpha.transpose_apply(c * u * gt), cache

    # -- constraints --------------------------------------------------------
    @torch.no_grad()
    def project_(self):
        self.tau.project_(lo=0.0)
        # gamma and W_beta are SHARED across layers under tie_attention: once per step is
        # enough (models/base.py::project_once; a no-op guard outside batched_projection)
        if project_once(self.gamma):
            self.gamma.project_(lo=0.05, hi=0.95)
        if self.rho is not None:             # None: similarity_scale="none" (guided prox)
            self.rho.project_(lo=0.1)
        if self.grouped and project_once(self.Wbeta):
            self.Wbeta.weight.clamp_(min=0.0)

    def extra_repr(self):
        return (f"M={self.M}, Mh={self.Mh}, nheads={self.nheads}, "
                f"window={self.window}, dK={self.dK}, sim_fun={self.sim_fun}")


# ===========================================================================
#  Fenchel (dual) wrapper -- Moreau's identity
# ===========================================================================
class FenchelProx(nn.Module):
    """`prox_{g*}(z) = z - prox_g(z)`.

    Turns soft-thresholding into clipping and group-thresholding into group
    clipping, which is what the LPDS / dual family of unrollings needs.

    When the wrapped prox offers a `fenchel` method it is used instead of the
    literal subtraction, which is the same map written in fewer elementwise
    passes. `SoftThreshold` provides one; anything that does not (the group
    prox, whose cost is the adjacency rather than the elementwise tail) falls
    back to `z - prox_g(z)` and is unaffected.
    """

    # Class-level so it can be flipped globally, matching
    # `_GaussConvNd.INPLACE_COMBINE`: a kill switch if the direct form ever
    # misbehaves, and what an A/B run toggles to measure what it is worth.
    DIRECT = True

    def __init__(self, prox):
        super().__init__()
        self.prox = prox

    def forward(self, z, sigma=None, cache=None):
        if self.DIRECT:
            direct = getattr(self.prox, "fenchel", None)
            if direct is not None:
                return direct(z, sigma, cache)
        zt, cache = self.prox(z, sigma, cache)
        return z - zt, cache

    def subgradient(self, z, sigma=None, cache=None):
        # dg* of the conjugate: the Moreau envelope of *this* map, which
        # telescopes.  z - prox_{g*}(z) = z - (z - prox_g(z)) = prox_g(z), so
        # the inner prox IS the answer -- forming it via two subtractions cost
        # two full M-channel temporaries and bought nothing.
        return self.prox(z, sigma, cache)

    def normal_cone(self, z, w, sigma=None):
        """`Pi_{N(z)}(w)` for THIS map's set (see `SoftThreshold.normal_cone`).
        Only the elementwise clip has one; the group clip's set is coupled
        through the learned adjacency and is not implemented."""
        nc = getattr(self.prox, "normal_cone", None)
        if nc is None:
            raise NotImplementedError(
                f"{type(self.prox).__name__} has no normal-cone selection; the "
                f"gradient-form dual FAS (fas_dual='gradient') needs one")
        return nc(z, w, sigma)

    @torch.no_grad()
    def project_(self):
        self.prox.project_()


# ===========================================================================
#  factory
# ===========================================================================
def build_prox(M, window=1, Mh=None, dual=False, **kws):
    """`window > 1` selects the group prox, otherwise plain soft-thresholding.

    Mirrors `LISTALayer`'s prox selection in `lista.jl`.
    """
    if window and window > 1:
        prox = GroupThreshold(M, Mh=Mh, window=window, **kws)
    else:
        prox = SoftThreshold(M, tau0=kws.get("tau0", 1e-2),
                             degrees=kws.get("degrees", 0))
    return FenchelProx(prox) if dual else prox
