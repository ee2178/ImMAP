"""
Guided group thresholding -- the prox at the heart of LGGS.

PyTorch port of Sljiva's `src/networks/guided_gt.jl` (`GuidedGroupThreshold`),
built on top of `models/prox.py::GroupThreshold` so that every piece the two
share -- the `Polynomial` fields tau / gamma / rho, the four pixel-wise
transforms W_theta / W_phi / W_alpha / W_beta and their per-head init, the
head <-> batch folding, the constraint projection -- is literally the same code.

What "guided" changes
---------------------
`GroupThreshold` builds ONE adjacency, `Gamma = row-sm(sim(W_theta z, W_phi z))`,
from the latent to itself, so the group energy at pixel j pools |W_alpha z|^2
over j's own neighbourhood.  The guided prox adds one adjacency PER GUIDE,

    Phi     = sim( W_theta z , W_phi z   ; window       )      self  branch
    Omega_g = sim( W_theta z , W_phi v_g ; guide_window )      guide branch, g = 1..G

normalises them (see below), and pools both branches into one energy

    xi_a = sqrt( Phi (W_alpha z)^2  +  sum_g Omega_g (W_alpha v_g)^2 )
    xi   = W_beta xi_a
    GT(z, v) = z * relu(1 - tau / xi)

The guides `v_g` are latent-domain maps -- in LGGS they are the layer's own
analysis operator applied to a fully-sampled prior image (`guided_lpds.jl`:
`v = l.analysis(w)`), so the same dictionary sees the target and the guide.

Separate guide transforms (`separate_guide_w=True`)
--------------------------------------------------
For a guide of a DIFFERENT contrast (PD guiding PDFS), the guide keys and energy need not live in
the image's feature space. `separate_guide_w` gives the guide its own W_phi^g, W_alpha^g:

    Omega_g = sim( W_theta z , W_phi^g v_g ; guide_window ),   guide energy (W_alpha^g v_g)^2

W_theta (the query, the image's) and W_beta (applied after pooling) stay shared. The copies start
equal to W_phi, W_alpha, so an untrained net is the shared-W net exactly, and LGGS ties them across
layers like every other W. Off by default (no new parameters, checkpoints unchanged).

Because the guide branch is what selects WHICH pixels group together, a
fully-sampled prior contributes its (undegraded) self-similarity structure to
the estimate without ever being added to it -- the estimate only inherits the
grouping, never the prior's intensities.  That is the property the longitudinal
setting wants: anatomy is shared across timepoints, contrast/pathology is not.

Normalisation: joint vs independent
-----------------------------------
`joint_softmax=True` (what every LGGS config uses) softmaxes across the
CONCATENATED neighbour axis of Phi and all Omega_g at once, so self and guide
weights compete inside a single simplex and their relative strength is learned
implicitly through the similarity.  `joint_softmax=False` gives each branch its
own row-softmax and blends them with a learned, noise-adaptive scalar
`omega in [0.05, 0.95]`:

    xi_a^2 = omega * Phi (W_alpha z)^2 + |1 - omega| * sum_g Omega_g (W_alpha v_g)^2

GUIDE LOGIT OFFSETS (`guide_logit_branches`, 2026-12-05): a learned logit c_g per guide branch and
head, added to every score of Omega_g inside the joint simplex,

    joint weight of (g, k) proportional to exp(s_gk + c_g)

so c_g -> -inf is the self-only threshold and c_g = 0 the plain joint softmax. Under gather it is
added to the scores; under flex / triton to the branch's log-sum-exp before `merge_joint` (the
same simplex exactly). A caller sets one per layer (models/guide_split.py's warm-up schedule).
With dK > 1 the fused merge applies every layer's own offsets to the cached adjacency, while
gather applies the rebuilding layer's (its softmax is materialised there); at dK = 1 they agree.

`guide_blend="additive"` drops the competition between self and guide altogether: each branch
keeps its own row-softmax and the guide energy is ADDED, scaled by a learned gain kappa >= 0
(noise-adaptive like tau) and averaged over the G guides:

    xi_a^2 = Phi (W_alpha z)^2 + kappa * (1/G) sum_g Omega_g (W_alpha v_g)^2

so a guide can only RAISE xi -- only relax the shrinkage -- and kappa = 0 is the self-only
threshold exactly. Under both blends above, a guide with no energy near a pixel still takes
weight from the self term, so the guided threshold there is STRICTER than no guide at all: new
enhancement the prior study lacks is shrunk harder. Read as a penalty (fixed adjacency,
W_alpha = W_beta = I), the additive threshold is a shrinkage step on tau sqrt(|z|^2 + kappa e(v)):
plain l1 where the guide is empty, a rounded corner where the prior study has structure. It runs
on every backend (independent branches, like the convex blend).

Note `window` and `guide_window` are independent.  The LGGS configs run
`windowsize=1` with `guide_windowsize=15`: a 1x1 self window is a single
neighbour, so under a joint softmax the self branch reduces to "this pixel's own
energy, competing against a 15x15 guide neighbourhood".  That is a legitimate
and deliberate configuration, not a degenerate one, so `window=1` is allowed
here (unlike `build_prox`, where `window=1` selects soft-thresholding).

Backends
--------
`gather` materialises the (B, Q, K) window values as a `Circulant`. It is the
only backend that carries the Alg.-4 adjacency BLEND (a convex combination of
materialised values) and complex features on every similarity.

`flex` / `triton` are fused: nothing of size (B, Q, K) is allocated and there is
no per-offset loop. Each branch is one windowed attention. They cover BOTH
normalisations:

  joint_softmax=False   independent branches, learned blend omega.
  joint_softmax=True    the SAME joint simplex as gather, without concatenating
      anything. A fused kernel normalises one attention at a time, but it also
      returns that attention's log-sum-exp, and a softmax over a union of
      windows factorises exactly:

          L_b   = log sum_{k in window b} exp(s_bk)                 (returned)
          pi_b  = softmax_b(L_b)                                    per query
          joint weight of (b, k) = pi_b * softmax_k(s_b)_k

      so the pooled energy is `sum_b pi_b * (Gamma_b v_b)` -- `merge_joint`.
      Every branch shares the query, so whatever per-query constant a backend
      leaves out of its scores cancels in pi.

Neither fused backend blends adjacencies across layers: on a refresh the new one
simply replaces the old (as in `GroupThreshold`). With dK = 1 that is the gather
model exactly; with dK > 1 it is the gather model minus the gamma blend, so a
checkpoint trained on gather does not transfer bit-for-bit.
"""

from __future__ import annotations

import copy
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.circulant_attention import Circulant, _abs2
from models.circulant_similarity import circulant_similarity_window
import models.circulant_flex as circulant_flex
from models.circulant_flex import FlexAdjacency, PointwiseAdjacency
from models.circulant_triton import TritonAdjacency
from models.circulant_window import WindowAdjacency
from models import compile_glue
from models.components import to_complex
from models.prox import ComplexPixelConv, GroupThreshold, PixelConv, Polynomial


def merge_joint(outs, lses, nheads):
    """The joint-softmax energy from per-branch attention outputs and their log-sum-exps.

    outs : list of (B, C, H, W)  -- `Gamma_b v_b`, each branch softmaxed on its own
    lses : list, each (B, heads, S) or (B * heads, S) with S = H * W, row-major
    Returns `sum_b softmax_b(lse)_b * outs_b`, the head's weight spread over its channels.
    """
    B, C, H, W = outs[0].shape
    d = C // nheads
    L = torch.stack([l.reshape(B, nheads, H, W) for l in lses], dim=0)     # (nb, B, h, H, W)
    # Broadcast each branch's weight over its head's d channels (heads are contiguous) rather
    # than repeating it to C channels, and take the branches with `unbind` (backward: a stack)
    # rather than by indexing (backward: a zero-filled tensor per branch, then their sum).
    pis = torch.softmax(L, dim=0).unsqueeze(3).unbind(0)                   # (B, h, 1, H, W)
    e = None
    for pi, o in zip(pis, outs):
        t = pi * o.reshape(B, nheads, d, H, W)
        e = t if e is None else e + t
    return e.reshape(B, C, H, W)


# ---------------------------------------------------------------------------------------------
# Glue for `compile_glue`: pure tensor functions around the attention, compiled once and shared
# by every layer (models/compile_glue.py says why only these). Planar codes, the LGGS layout:
# a 1 x 1 self window (Gamma = I) and materialised guide windows (WindowAdjacency).
# ---------------------------------------------------------------------------------------------
def _glue_abs2_planar(t):
    B, C2, H, W = t.shape
    return (t * t).reshape(B, 2, C2 // 2, H, W).sum(dim=1)


def _glue_energy_pre(za, guide_alphas, nheads):
    """Planar W_alpha z and W_alpha v_g -> the self energy (image layout; Gamma = I) and each
    guide energy straight in the attention's sequence layout, (B * h, H * W, Mh / h)."""
    e_self = _glue_abs2_planar(za)
    seqs = []
    for ga in guide_alphas:
        e = _glue_abs2_planar(ga)
        B, C, H, W = e.shape
        seqs.append(e.reshape(B * nheads, C // nheads, H * W).transpose(1, 2).contiguous())
    return e_self, seqs


def _glue_envelope_post(e_self, guide_out_seqs, lses, nheads, eps):
    """The guide branches' attention outputs (sequence layout) back on the image grid, merged
    with the self energy in the joint simplex, -> sqrt(energy + eps)."""
    B, C, H, W = e_self.shape
    outs = [e_self] + [o.transpose(1, 2).reshape(B, C, H, W) for o in guide_out_seqs]
    return torch.sqrt(merge_joint(outs, lses, nheads) + eps)


# One comparison against the gather backend per (backend, similarity, heads) per process:
# the fused joint softmax cannot be run on the CPU dev box, so its first use on a GPU checks
# itself. IMMAP_SKIP_FUSED_CHECK=1 skips it.
_FUSED_JOINT_CHECKED = set()


def fused_check_tolerance():
    """How closely a fused backend must match gather in the one-off self-check.

    models/groupcdl.py sets `torch.set_float32_matmul_precision("high")` at import, and
    FlexAttention's kernel then forms q.k with TF32 dot products: ~10 mantissa bits, so its
    scores -- and the attention built from them -- carry ~1e-3 of relative error against
    gather's IEEE arithmetic. That is precision, not a disagreement: measured 2026-10-09 on an
    A100, flex / distance came out at 1.0e-3, right ON the old fixed tolerance, so the check
    passed or failed with the random weights. A real fault (a wrong window, a lost constant, a
    mis-merged branch) is off by tens of percent, so 2e-2 still separates the two.
    """
    get = getattr(torch, "get_float32_matmul_precision", None)
    ieee = get is None or get() == "highest"
    return 1e-3 if ieee else 2e-2


def as_guide_list(v):
    """Normalise the guide argument to a list of (B, C, H, W) tensors.

    Accepts `None` (no guide), a single tensor, a stacked `(B, G, C, H, W)`
    tensor, or a list/tuple of tensors.  Julia stacks guides along the batch
    axis and reshapes them out again (`vg = reshape(v, ..., :, batchsize)`);
    an explicit G axis says the same thing without the reshape convention.
    """
    if v is None:
        return []
    if isinstance(v, (list, tuple)):
        return list(v)
    if v.dim() == 5:
        return [v[:, g] for g in range(v.shape[1])]
    return [v]


def _pixel_matrix(pix):
    """A PixelConv's weight as the dense (cout, cin) matrix it applies (block-diagonal in groups)."""
    W = pix.weight[:, :, 0, 0]
    if pix.groups == 1:
        return W
    return torch.block_diag(*W.split(pix.cout // pix.groups, dim=0))


class ProjectedGuide:
    """A guide latent `v = A w`, held only through the two maps the guided prox reads from it.

    The prox never uses `v` itself -- only `W_alpha v` (the guide energy, every layer) and
    `W_phi v` (the guide keys, on an adjacency refresh). Both are linear in `w`, so each is ONE
    strided conv of the guide IMAGE with the composed weight `W_. A` (Mh x C x P x P):

        W_alpha (A w) = (W_alpha A) w

    which skips the M-channel latent (M = 169 vs Mh = 64 in LGGS), both 1x1 convs on it, and
    keeps only the C-channel guide image for the backward. Exact in exact arithmetic; the
    reduction order differs, so ~1e-6 relative in fp32. Built lazily and memoised: a refresh
    layer forms both maps in one conv, every other layer forms W_alpha v alone.

    `IMMAP_GUIDE_FUSED=0` (or `ProjectedGuide.FUSE = False`) restores `v = A w` as a tensor.

    `planar=True` returns each map as a real `[re; im]` stack (the planar STATE's form) instead
    of a complex tensor -- the conv produces the two halves anyway, so that costs nothing.
    """

    FUSE = os.environ.get("IMMAP_GUIDE_FUSED", "1") != "0"

    __slots__ = ("w", "analysis", "prox", "planar", "_alpha", "_phi")

    def __init__(self, w, analysis, prox, planar=False):
        self.w, self.analysis, self.prox, self.planar = w, analysis, prox, bool(planar)
        self._alpha = self._phi = None

    @classmethod
    def supported(cls, w, analysis, prox):
        """The composition is expressible: a grouped prox, bias-free convs, an ordinary (not
        planar-state) guide image."""
        if not (cls.FUSE and getattr(prox, "grouped", False)):
            return False
        a = analysis
        if getattr(a, "groups", 1) != 1 or a.conv_real.bias is not None:
            return False
        if a.conv_imag is not None and a.conv_imag.bias is not None:
            return False
        maps = (prox.guide_Walpha, prox.guide_Wphi)
        if not all(isinstance(p, PixelConv) for p in maps):
            return False                       # a GuideKeyNet is not a 1x1: no pre-composition
        if any(p.conv.bias is not None for p in maps):
            return False
        if any(isinstance(p, ComplexPixelConv) for p in maps) and not a.complex:
            return False                       # complex-linear W on a real analysis: not composed
        return w.dim() == 4 and w.shape[1] == a.conv_real.in_channels

    def _project(self, pixes):
        a = self.analysis
        Wp = torch.cat([_pixel_matrix(p) for p in pixes], dim=0)             # (n Mh, M)
        wr = torch.einsum("hm,mcpq->hcpq", Wp, a.conv_real.weight)
        N = wr.shape[0]
        # complex-linear maps (ComplexPixelConv, W = W_r + i W_i): (W_r + i W_i)(A_r + i A_i)
        # = (W_r A_r - W_i A_i) + i (W_r A_i + W_i A_r); supported() guarantees a complex A
        cplx_w = any(isinstance(p, ComplexPixelConv) for p in pixes)

        def conv(x, W):
            return F.conv2d(x, W, stride=a.stride, padding=a.padding)

        x = self.w
        n = N // len(pixes)
        if a.complex:
            wi = torch.einsum("hm,mcpq->hcpq", Wp, a.conv_imag.weight)
            if cplx_w:
                Wpi = torch.cat([p.weight_imag[:, :, 0, 0] if isinstance(p, ComplexPixelConv)
                                 else torch.zeros_like(_pixel_matrix(p)) for p in pixes], dim=0)
                wr = wr - torch.einsum("hm,mcpq->hcpq", Wpi, a.conv_imag.weight)
                wi = wi + torch.einsum("hm,mcpq->hcpq", Wpi, a.conv_real.weight)
            if self.planar:
                # ONE conv whose output is already planar, map by map -- rows [re_m; im_m] from
                # the block weight [[wr, -wi], [wi, wr]] on [xr; xi] -- so nothing is sliced out
                # of an activation (each slice's backward zero-fills a full-size gradient; the
                # weights are what gets cut here, and they are tiny).
                blocks = []
                for r_, i_ in zip(wr.split(n, dim=0), wi.split(n, dim=0)):
                    if x.is_complex():
                        blocks += [torch.cat((r_, -i_), dim=1), torch.cat((i_, r_), dim=1)]
                    else:
                        blocks += [r_, i_]
                xin = torch.cat((x.real, x.imag), dim=1) if x.is_complex() else x
                o = conv(xin, torch.cat(blocks, dim=0))
                return list(o.split(2 * n, dim=1)) if len(pixes) > 1 else [o]
            wc = torch.cat([wr, wi], 0)
            if x.is_complex():
                # (xr + i xi)(wr + i wi): all four real products from ONE conv, with the
                # real / imaginary halves stacked on the batch axis and the weights on the
                # output axis
                B = x.shape[0]
                o = conv(torch.cat([x.real, x.imag], dim=0), wc)
                re, im = o[:B, :N] - o[B:, N:], o[:B, N:] + o[B:, :N]
            else:
                o = conv(x, wc)
                re, im = o[:, :N], o[:, N:]
            pairs = zip(re.split(n, dim=1), im.split(n, dim=1))
            if self.planar:
                return [torch.cat((r, i), dim=1) for r, i in pairs]
            return [torch.complex(r, i) for r, i in pairs]
        if x.is_complex():
            out = torch.complex(conv(x.real, wr), conv(x.imag, wr))
        else:
            out = conv(x, wr)
        return list(out.split(n, dim=1))

    @property
    def alpha(self):
        """`W_alpha A w`."""
        if self._alpha is None:
            self._alpha, = self._project([self.prox.guide_Walpha])
        return self._alpha

    @property
    def phi(self):
        """`W_phi A w` (formed together with `W_alpha A w` when that is still to come)."""
        if self._phi is None:
            if self._alpha is None:
                self._phi, self._alpha = self._project([self.prox.guide_Wphi,
                                                        self.prox.guide_Walpha])
            else:
                self._phi, = self._project([self.prox.guide_Wphi])
        return self._phi


# ---------------------------------------------------------------------------
#  A richer guide key map (2026-12-03)
# ---------------------------------------------------------------------------
GUIDE_KEYS = ("pixel", "conv3", "conv3x2", "unet")


def _real_apply(f, x):
    """A real-weighted map `f` on a complex tensor, `f(Re x) + i f(Im x)`, in ONE call (the halves
    stacked on the batch axis) -- linear maps only; PixelConv's convention."""
    B = x.shape[0]
    o = f(torch.cat([x.real, x.imag], dim=0))
    return torch.complex(o[:B], o[B:])


class _CConv(nn.Module):
    """A complex-LINEAR k x k conv, (W_r + i W_i) * z, one group: the key nets' conv when the base
    W_phi^g is complex-linear (ComplexPixelConv, complex_proj). `real` and `imag` are nn.Conv2d's
    holding W_r and W_i; both start at torch's init scaled by 1 / sqrt(2), so E|W|^2 is a real
    conv's."""

    def __init__(self, cin, cout, k):
        super().__init__()
        self.real = nn.Conv2d(cin, cout, k, padding=k // 2, bias=False)
        self.imag = nn.Conv2d(cin, cout, k, padding=k // 2, bias=False)
        with torch.no_grad():
            self.real.weight.mul_(2 ** -0.5)
            self.imag.weight.mul_(2 ** -0.5)

    def forward(self, z):
        B, n = z.shape[0], self.real.out_channels
        o = F.conv2d(torch.cat([z.real, z.imag], 0),
                     torch.cat([self.real.weight, self.imag.weight], 0), padding=self.real.padding)
        return torch.complex(o[:B, :n] - o[B:, n:], o[B:, :n] + o[:B, n:])


def _apply(conv, z):
    """A key-net conv on a complex z: complex-linear (_CConv) or real-weighted (nn.Conv2d)."""
    return conv(z) if isinstance(conv, _CConv) else _real_apply(conv, z)


@torch.no_grad()
def _zero_(conv):
    for c in ((conv.real, conv.imag) if isinstance(conv, _CConv) else (conv,)):
        c.weight.zero_()


class _ComplexThreshold(nn.Module):
    """sgn(z) relu(|z| - t): the complex soft threshold, one learned t per channel (init 0, the
    identity). Equivariant to a global phase, unlike a ReLU on Re / Im, so the guide keys still
    rotate with the guide's phase and the phase-invariant similarity keeps its meaning."""

    def __init__(self, c):
        super().__init__()
        self.t = nn.Parameter(torch.zeros(1, int(c), 1, 1))

    def forward(self, z):
        a = z.abs()
        return z * (F.relu(a - self.t) / a.clamp_min(1e-12))


class _KeyUNet(nn.Module):
    """A small complex UNet, cin -> cout codes: 3x3 convs with real weights, the complex soft
    threshold between them, average-pool down / bilinear up. `widths` per level."""

    def __init__(self, cin, cout, widths=(32, 64, 96), complex_w=False):
        super().__init__()
        ws = [int(w) for w in widths]

        def conv(a, b, k=3):
            return _CConv(a, b, k) if complex_w else nn.Conv2d(a, b, k, padding=k // 2, bias=False)
        self.down = nn.ModuleList()
        self.dthr = nn.ModuleList()
        for i, w in enumerate(ws):
            self.down.append(nn.ModuleList([conv(cin if i == 0 else ws[i - 1], w), conv(w, w)]))
            self.dthr.append(nn.ModuleList([_ComplexThreshold(w), _ComplexThreshold(w)]))
        self.up = nn.ModuleList()
        self.uthr = nn.ModuleList()
        for i in range(len(ws) - 1):
            self.up.append(nn.ModuleList([conv(ws[i] + ws[i + 1], ws[i]), conv(ws[i], ws[i])]))
            self.uthr.append(nn.ModuleList([_ComplexThreshold(ws[i]), _ComplexThreshold(ws[i])]))
        self.head = conv(ws[0], cout, 1)
        self.m = 2 ** (len(ws) - 1)

    def forward(self, z):
        H, W = z.shape[-2:]
        ph, pw = (-H) % self.m, (-W) % self.m
        if ph or pw:
            z = _real_apply(lambda t: F.pad(t, (0, pw, 0, ph), mode="reflect"), z)
        skips = []
        for i, ((c1, c2), (t1, t2)) in enumerate(zip(self.down, self.dthr)):
            if i:
                z = _real_apply(lambda t: F.avg_pool2d(t, 2), z)
            z = t2(_apply(c2, t1(_apply(c1, z))))
            skips.append(z)
        for i in reversed(range(len(self.up))):
            s = skips[i]
            z = _real_apply(lambda t: F.interpolate(t, size=s.shape[-2:], mode="bilinear",
                                                    align_corners=False), z)
            (c1, c2), (t1, t2) = self.up[i], self.uthr[i]
            z = t2(_apply(c2, t1(_apply(c1, torch.cat([s, z], dim=1)))))
        return _apply(self.head, z)[..., :H, :W]


class GuideKeyNet(nn.Module):
    """W_phi^g, the guide's KEY map (separate_guide_w), beyond LGGS's 1x1 -- a cheap way to let
    a guide of another contrast reach the target's key space (`guide_key`):

        conv3     one 3x3 conv, Mh x M x 3 x 3 (~97k at LGGS's 169 -> 64), REPLACING the 1x1;
                  its centre tap starts at the 1x1's weights, the rest at zero
        conv3x2   the 1x1 plus a branch 3x3 -> soft threshold -> 3x3 (hidden Mh, ~145k in all)
        unet      the 1x1 plus a branch: a small complex UNet (`width` x (1, 2, 3) over three
                  levels, ~0.43M at width 32; a few hundred k against LGGS's ~1M)

    The branches' last conv starts at zero, so EVERY variant starts as lggs_guide_w exactly.
    Real weights on complex codes (PixelConv's convention); the soft threshold is phase-
    equivariant (_ComplexThreshold). Takes and returns a complex latent or the planar state
    ([re; im] on the channel axis), as PixelConv does. Not a linear map, so ProjectedGuide's
    pre-composition with the analysis conv is off for it (the latent is formed instead).

    A complex-linear base (ComplexPixelConv, complex_proj; 2026-12-04) makes every conv complex-
    linear too (_CConv): the linear path copies W_r and W_i, the branches' last convs start at zero
    in both parts, so the start is still exact."""

    def __init__(self, base, kind, width=None):
        super().__init__()
        if kind not in GUIDE_KEYS[1:]:
            raise ValueError(f"guide_key must be one of {GUIDE_KEYS}, got {kind!r}")
        self.kind, self.cin, self.cout = kind, base.cin, base.cout
        self.complex_w = isinstance(base, ComplexPixelConv)
        cw = self.complex_w
        w0 = base.weight.detach()                                     # (cout, cin / g, 1, 1)
        w0i = base.weight_imag.detach() if cw else None

        def conv(a, b, k):
            return _CConv(a, b, k) if cw else nn.Conv2d(a, b, k, padding=k // 2, bias=False,
                                                        groups=base.groups if (a, b) == (
                                                            self.cin, self.cout) else 1)
        k_lin = 3 if kind == "conv3" else 1
        self.lin = conv(self.cin, self.cout, k_lin)
        c = k_lin // 2
        with torch.no_grad():                    # the linear path starts as the 1x1 (its centre tap)
            parts = ((self.lin.real, w0), (self.lin.imag, w0i)) if cw else ((self.lin, w0),)
            for cv, w in parts:
                cv.weight.zero_()
                cv.weight[:, :, c:c + 1, c:c + 1].copy_(w)
        self.branch = None
        if kind == "conv3x2":
            h = int(width or self.cout)
            self.branch = nn.ModuleList([conv(self.cin, h, 3), _ComplexThreshold(h),
                                         conv(h, self.cout, 3)])
            _zero_(self.branch[2])
        elif kind == "unet":
            w = int(width or 32)
            self.branch = _KeyUNet(self.cin, self.cout, (w, 2 * w, 3 * w), complex_w=cw)
            _zero_(self.branch.head)

    @property
    def weight(self):
        """The linear path's (real part of the) weight, the 1x1's or the 3x3's: what diagnostics
        read."""
        return self.lin.real.weight if self.complex_w else self.lin.weight

    def _complex(self, z):
        out = _apply(self.lin, z)
        if self.branch is None:
            return out
        if isinstance(self.branch, nn.ModuleList):
            c1, thr, c2 = self.branch
            return out + _apply(c2, thr(_apply(c1, z)))
        return out + self.branch(z)

    def forward(self, x):
        if torch.is_complex(x):
            return self._complex(x)
        if x.dim() == 4 and x.shape[1] == 2 * self.cin:                 # the planar state
            o = self._complex(torch.complex(x[:, :self.cin], x[:, self.cin:]))
            return torch.cat([o.real, o.imag], dim=1)
        if self.complex_w:
            raise TypeError("a complex-linear key net needs a complex (or planar) latent")
        if self.kind == "conv3":                                       # a real latent
            return self.lin(x)
        return self._complex(torch.complex(x, torch.zeros_like(x))).real

    def extra_repr(self):
        n = sum(p.numel() for p in self.parameters())
        return f"kind={self.kind}, {self.cin} -> {self.cout}, params={n}"


class GuidedGroupThreshold(GroupThreshold):
    """`GroupThreshold` with one extra adjacency per guide.  See module docstring.

    Extra arguments over `GroupThreshold`:

    guide_window : int, odd
        Window side of the guide branches.  Defaults to `window`.
    joint_softmax : bool
        Normalise self + guide branches in ONE simplex (True, the LGGS setting)
        or independently with a learned blend `omega` (False).
    guide_blend : None | "joint" | "convex" | "additive"
        How the guide energy meets the self energy. None follows `joint_softmax`
        ("joint" / "convex"); given, it OVERRIDES `joint_softmax`. "additive" adds
        the guides' mean energy scaled by a learned gain `guide_gain` (kappa >= 0,
        starting at `guide_gain0`); see the module docstring.

    `forward` takes the guide explicitly: `prox(z, guide, sigma, cache)`.  With
    `guide=None` it falls back to `GroupThreshold.forward` -- the self-only view
    that shares every weight, which is what `guided_lpds.jl` reaches for via
    `GroupThreshold(ggt)` on the no-guide code path.
    """

    def __init__(self, M, guide_window=None, joint_softmax=True, guide_blend=None,
                 guide_gain0=1.0, triton_materialize=False, self_sim_fun=None,
                 adj_blend=True, similarity_scale="learned", separate_guide_w=False,
                 guide_key="pixel", guide_key_width=None, guide_logit_branches=0,
                 guide_logit0=0.0, **kws):
        super().__init__(M, **kws)
        # the guide's own key / energy transforms (module docstring); copies of the image's
        self.separate_guide_w = bool(separate_guide_w) and self.grouped
        if guide_key not in GUIDE_KEYS:
            raise ValueError(f"guide_key must be one of {GUIDE_KEYS}, got {guide_key!r}")
        if guide_key != "pixel" and not self.separate_guide_w:
            raise ValueError(f"guide_key={guide_key!r} replaces the guide's OWN W_phi^g: it "
                             f"needs separate_guide_w=True and a grouped prox (Mh set)")
        self.guide_key = guide_key
        if self.separate_guide_w:
            self.Wphi_g = copy.deepcopy(self.Wphi)
            self.Walpha_g = copy.deepcopy(self.Walpha)
            if guide_key != "pixel":                    # GuideKeyNet: starts as the 1x1 copy
                # built on a forked RNG, so every later init draws what it draws without it: a
                # guide_key net starts bitwise as the separate_guide_w one of the same seed
                with torch.random.fork_rng(devices=[]):
                    self.Wphi_g = GuideKeyNet(self.Wphi_g, guide_key, guide_key_width)
        # Paper-alignment switches (notes/lggs_paper_alignment.md). Defaults are the port's
        # behaviour, so existing configs and checkpoints are unchanged.
        #   self_sim_fun      similarity of the SELF block S_zz; None = `sim_fun`, as before.
        #                     The paper (arXiv 2610.22643, Sec. III-D, Eqs. 7, 15) applies the
        #                     phase-invariant form only to guide terms: plain "distance" here.
        #   adj_blend         blend a rebuilt adjacency with the previous one (Alg. 4 of
        #                     GroupCDL, gather backend only). The paper forms Gamma afresh.
        #   similarity_scale  "learned": the noise-adaptive rho scaling of q, k (group.jl);
        #                     "none": no scale -- the paper's softmax has no temperature.
        self.self_sim = self.sim_fun if self_sim_fun is None else str(self_sim_fun)
        self.adj_blend = bool(adj_blend)
        if similarity_scale not in ("learned", "none"):
            raise ValueError(f"similarity_scale must be 'learned' or 'none'; "
                             f"got {similarity_scale!r}")
        self.similarity_scale = similarity_scale
        if similarity_scale == "none":
            self.rho = None
        if (self.attn_backend in ("triton", "flex") and self.self_sim != self.sim_fun
                and self.window > 1):
            # a 1 x 1 self window is closed-form for any similarity (PointwiseAdjacency);
            # a wider one would need a second fused kernel family
            raise ValueError(f"self_sim_fun={self.self_sim!r} differs from sim_fun on the "
                             f"{self.attn_backend} backend, which supports that only for a "
                             f"1 x 1 self window (window={self.window})")
        # triton backend: hold each window branch's softmax weights (models/circulant_window.py)
        # instead of re-running the fused attention on every apply. The same map; a pure
        # performance switch, so it may be flipped on a trained checkpoint.
        self.triton_materialize = bool(triton_materialize)
        self.guide_window = int(self.window if guide_window is None
                                else guide_window)
        assert self.guide_window % 2 == 1, "guide window side must be odd"
        if guide_blend is None:
            guide_blend = "joint" if joint_softmax else "convex"
        if guide_blend not in ("joint", "convex", "additive"):
            raise ValueError(f"guide_blend must be 'joint', 'convex' or 'additive'; "
                             f"got {guide_blend!r}")
        self.guide_blend = guide_blend
        self.joint_softmax = guide_blend == "joint"

        # joint softmax on flex / triton: exact, through the branches' log-sum-exps
        # (module docstring, `merge_joint`)
        self.joint_fused = self.joint_softmax and self.attn_backend != "gather"

        # GUIDE LOGIT OFFSETS (2026-12-05; module docstring): one learned logit per guide branch
        # and head, added to every score of that branch inside the joint simplex. Not tied across
        # layers. 0 branches: none (no parameter; checkpoints unchanged).
        n_logit = int(guide_logit_branches or 0)
        if n_logit and guide_blend != "joint":
            raise ValueError("guide logit offsets act inside the joint softmax: they need "
                             f"guide_blend='joint', got {guide_blend!r}")
        self.guide_logit = (nn.Parameter(torch.full((n_logit, self.nheads), float(guide_logit0)))
                            if n_logit else None)

        # Only the non-joint path has a blend to learn; the joint softmax makes
        # the branches compete directly, so `omega` would be redundant there
        # (`guided_gt.jl` installs a NoOpLayer in exactly that case).
        self.omega = Polynomial(self.nheads, degrees=0, tau0=0.5) \
            if guide_blend == "convex" else None
        # the additive gain kappa: per head, noise-adaptive with the threshold's own degree
        self.guide_gain = Polynomial(self.nheads, degrees=self.tau.degrees,
                                     tau0=float(guide_gain0)) \
            if guide_blend == "additive" else None

    # -- projections ---------------------------------------------------------
    def _rho_scale(self, x, sq):
        if sq is None:                                  # similarity_scale="none"
            return x
        return x / sq if self.rho_inv else x * sq

    def _qk_scale(self, z, sigma):
        """sqrt(rho + eps), doubled for a planar code's halves -- or None without a scale."""
        if self.rho is None:
            return None
        sq = torch.sqrt(self.rho(sigma, ref=z) + self.eps)
        if self._is_planar_state(z) and sq.shape[1] > 1:
            sq = torch.cat((sq, sq), dim=1)            # planar q, k: one rho per PAIR
        return sq

    def _scaled_qk(self, z, sigma):
        """The unguided fallback's q, k (GroupThreshold), honouring similarity_scale."""
        if self.rho is not None:
            return super()._scaled_qk(z, sigma)
        return (self.Wtheta(z) if self.grouped else z), (self.Wphi(z) if self.grouped else z)

    def _project_qk(self, z, guides, sigma):
        """Query from `z`, keys from `z` and each guide, all sharing one rho.

        `scaled_qk` in `group.jl` computes rho once per call; the guided
        forwards then reuse the SAME rho for every guide key (`_guided_key` in
        the flash variant makes this explicit).  Sharing it is what keeps the
        self and guide similarities on a common scale, which a joint softmax
        needs to mean anything.
        """
        sq = self._qk_scale(z, sigma)
        planar = self._is_planar_state(z)
        q = self._rho_scale(self.Wtheta(z) if self.grouped else z, sq)
        k_self = self._rho_scale(self.Wphi(z) if self.grouped else z, sq)
        k_guides = [self._rho_scale(self._guide_phi(g), sq) for g in guides]
        if planar:
            # The attention backends take complex features (flex: [re; im] per head). At Mh
            # channels, on a refresh only, converting here is cheap -- GroupThreshold does it too.
            conv = self._heads_ri if self.attn_backend == "flex" else to_complex
            q, k_self, k_guides = conv(q), conv(k_self), [conv(k) for k in k_guides]
        return q, k_self, k_guides

    # the transforms a GUIDE goes through: its own with separate_guide_w, else the image's
    @property
    def guide_Walpha(self):
        return self.Walpha_g if self.separate_guide_w else self.Walpha

    @property
    def guide_Wphi(self):
        return self.Wphi_g if self.separate_guide_w else self.Wphi

    # a guide is a latent tensor, or a `ProjectedGuide` that forms these maps directly
    def _guide_alpha(self, g):
        if isinstance(g, ProjectedGuide):
            return g.alpha
        return self.guide_Walpha(g) if self.grouped else g

    def _guide_phi(self, g):
        if isinstance(g, ProjectedGuide):
            return g.phi
        return self.guide_Wphi(g) if self.grouped else g

    # -- adjacencies ---------------------------------------------------------
    def _fused_branch(self, q, k, win, sim=None):
        """One independently-normalised branch on the flex / triton backend. `sim` defaults to
        `sim_fun`; the self branch passes `self_sim`."""
        sim = self.sim_fun if sim is None else sim
        if win == 1 and circulant_flex.POINTWISE_SELF and self.attn_backend == "triton":
            # One neighbour: Gamma = I and the lse is the score at the pixel itself, with the
            # true complex modulus -- the triton kernel's convention, without its launch (fwd,
            # bwd, and once per layer in apply). The LGGS self window is 1.
            return PointwiseAdjacency(q, k, sim=sim, heads=self.nheads)
        if self.attn_backend == "triton" and self.triton_materialize:
            return WindowAdjacency(q, k, win, sim=sim, heads=self.nheads)
        if self.attn_backend == "triton":
            return TritonAdjacency(q, k, win, sim=sim,
                                   heads=self.nheads,
                                   block_m=self.triton_block_m)
        q, k = self._stack_ri(q), self._stack_ri(k)
        if win == 1 and circulant_flex.POINTWISE_SELF:
            # one neighbour: the identity and a pointwise score, no attention kernel
            return PointwiseAdjacency(q, k, sim=sim, heads=self.nheads)
        # The mask must be THIS branch's window. It used to be the self window for every
        # branch, so with window != guide_window (LGGS: 1 vs 15) a flex guide branch attended
        # over the self window only.
        return FlexAdjacency(q, k, win, sim=sim, heads=self.nheads,
                             block_mask=self._flex_block_mask(q, win),
                             compiled=self._flex_fn)

    # -- guide logit offsets ---------------------------------------------------
    def _check_logit_branches(self, n):
        if n != self.guide_logit.shape[0]:
            raise ValueError(f"this prox has guide logit offsets for "
                             f"{self.guide_logit.shape[0]} guide branch(es), got {n}")

    def _offset_scores(self, s, c):
        """Gather scores (B * heads, Q, K) + the branch's per-head logit c (heads,)."""
        return (s.reshape(-1, self.nheads, *s.shape[1:])
                + c.to(s.dtype).view(1, -1, 1, 1)).reshape(s.shape)

    def _offset_lses(self, lses):
        """The fused branches' log-sum-exps with each guide branch's logit added: a constant
        on every score of a branch is a constant on its log-sum-exp, so the joint simplex of
        `merge_joint` is the offset one exactly, with no kernel change."""
        if self.guide_logit is None:
            return lses
        self._check_logit_branches(len(lses) - 1)
        out = [lses[0]]
        for l, c in zip(lses[1:], self.guide_logit):
            out.append((l.reshape(-1, self.nheads, l.shape[-1])
                        + c.to(l.dtype).view(1, -1, 1)).reshape(l.shape))
        return out

    def _build_adjacencies(self, z, guides, sigma):
        """`(Phi, [Omega_g])`, normalised jointly or independently."""
        q, k_self, k_guides = self._project_qk(z, guides, sigma)

        if self.attn_backend != "gather":
            # One independent windowed attention per branch. Under joint_softmax
            # they are merged afterwards through their log-sum-exps (forward).
            return (self._fused_branch(q, k_self, self.window, sim=self.self_sim),
                    [self._fused_branch(q, kg, self.guide_window)
                     for kg in k_guides])

        return self._gather_adjacencies(q, k_self, k_guides, tuple(z.shape[-2:]))

    def _gather_adjacencies(self, q, k_self, k_guides, spatial, offsets=True):
        qh = self._to_heads(q)
        s_phi, col_phi, crow_phi = circulant_similarity_window(
            self.self_sim, qh, self._to_heads(k_self), self.window)
        branches = [circulant_similarity_window(
            self.sim_fun, qh, self._to_heads(kg), self.guide_window)
            for kg in k_guides]

        if s_phi.is_complex():
            raise ValueError(
                f"sim_fun={self.sim_fun!r} is complex-valued; the softmax needs "
                f"a real similarity (distance / realdot / pidot / pidistance).")

        if self.joint_softmax:
            # `CircAtt.joint_softmax(S_Phi, S_Omega_1, ...)`: one simplex over
            # the concatenated neighbour axis, split back afterwards.
            if offsets and self.guide_logit is not None:
                self._check_logit_branches(len(branches))
                branches = [(self._offset_scores(b[0], c),) + tuple(b[1:])
                            for b, c in zip(branches, self.guide_logit)]
            sizes = [s_phi.shape[-1]] + [b[0].shape[-1] for b in branches]
            cat = torch.cat([s_phi] + [b[0] for b in branches], dim=-1)
            parts = torch.split(F.softmax(cat, dim=-1), sizes, dim=-1)
            v_phi, v_omegas = parts[0], parts[1:]
        else:
            v_phi = F.softmax(s_phi, dim=-1)
            v_omegas = [F.softmax(b[0], dim=-1) for b in branches]

        Phi = Circulant(v_phi, col_phi, crow_phi, spatial, self.window)
        Omegas = [Circulant(v, b[1], b[2], spatial, self.guide_window)
                  for v, b in zip(v_omegas, branches)]
        return Phi, Omegas

    def adjacencies_of(self, z, guides, sigma, cache):
        """Fetch / build / blend `(Phi, [Omega_g])`, mirroring `gamma_of`.

        Same Alg.-4 schedule as the unguided prox -- built on the first call,
        rebuilt every `dK` layers as a convex blend with the previous pair,
        reused in between -- with the blend applied to the self and guide
        adjacencies alike (`guided_gt.jl` blends `Phi` and every `Omega_g` with
        the same gamma).  The fused backends have no materialised values to
        blend and re-cache outright.
        """
        if cache is None:
            cache = {}
        prev = cache.get("Phi")
        if prev is None:
            cache["Phi"], cache["Omega"] = self._build_adjacencies(
                z, guides, sigma)
            cache["gdupdate"] = 1
        elif cache.get("gdupdate", 0) % self.dK == 0:
            Phi_new, Om_new = self._build_adjacencies(z, guides, sigma)
            if isinstance(Phi_new, Circulant) and self.adj_blend:
                g = self.gamma(sigma, ref=z).reshape(-1)          # (nheads,)
                g = g.repeat(z.shape[0]).view(-1, 1, 1)           # (B*h, 1, 1)

                def blend(old, new):
                    return old._like(old.values
                                     + g * (new.values - old.values))

                cache["Phi"] = blend(prev, Phi_new)
                cache["Omega"] = [blend(o, n)
                                  for o, n in zip(cache["Omega"], Om_new)]
            else:
                cache["Phi"], cache["Omega"] = Phi_new, Om_new
        cache["gdupdate"] = (cache.get("gdupdate", 0) + 1) % self.dK
        return cache["Phi"], cache["Omega"], cache

    # -- cross branch --------------------------------------------------------
    def _cross_adjacency(self, q_lat, k_lat, sigma):
        """One attention whose QUERY is not `z`: sim(W_theta q_lat, W_phi k_lat) over the guide
        window, with its OWN row-softmax. Same projections and rho as every other branch, so it
        adds no parameters; it stays out of the joint simplex because its query differs and the
        scores are not comparable with the self / guide ones."""
        sq = self._qk_scale(q_lat, sigma)
        q = self._rho_scale(self.Wtheta(q_lat) if self.grouped else q_lat, sq)
        k = self._rho_scale(self.Wphi(k_lat) if self.grouped else k_lat, sq)
        if self.attn_backend != "gather":
            return self._fused_branch(q, k, self.guide_window)
        s, col, crow = circulant_similarity_window(
            self.sim_fun, self._to_heads(q), self._to_heads(k), self.guide_window)
        return Circulant(F.softmax(s, dim=-1), col, crow, tuple(q_lat.shape[-2:]),
                         self.guide_window)

    # -- blend weight --------------------------------------------------------
    def _omega_map(self, z, sigma, poly=None):
        """`omega` (or another per-head Polynomial) broadcast to the Mh channels of the energy."""
        w = (self.omega if poly is None else poly)(sigma, ref=z)    # (1, nheads, 1, 1)
        if self.nheads > 1:
            width = (self.Mh if self.grouped else self.M) // self.nheads
            w = w.repeat_interleave(width, dim=1)
        return w

    # -- prox ----------------------------------------------------------------
    def forward(self, z, guide=None, sigma=None, cache=None, cross=None, dual=False):
        """`cross` (optional) adds one branch that attends between two OTHER latents:

            cross = {"query": fn() -> (B, M, H, W),   evaluated only when the adjacency refreshes
                     "guide": (B, M, H, W),           the keys, and the values whose energy is pooled
                     "weight": broadcastable to (B, M, 1, 1), >= 0}

            Xi   = row-softmax( sim( W_theta query , W_phi guide ; guide_window ) )
            xi^2 <- xi^2 + weight * ( W_beta sqrt( Xi (W_alpha guide)^2 ) )^2

        i.e. its group energy is ADDED per atom, scaled by `weight`, so it can only raise xi and
        therefore only relax the shrinkage of the atoms it is weighted onto. Like every guide it
        enters through the adjacency alone. Refreshed on the same dK schedule as Phi (rebuilt,
        not blended). cross=None is the prox exactly as before.

        `dual=True` returns the Fenchel map `z - prox(z)` = `z * min(1, tau / xi)` (group
        clipping) formed directly, one full-size pass instead of two. `GuidedFenchelProx` uses it.
        """
        guides = as_guide_list(guide)
        if not guides and cross is None:
            # Self-only view sharing every weight -- `GroupThreshold(ggt)`.
            if dual:
                return super().fenchel(z, sigma, cache)
            return super().forward(z, sigma, cache)

        refresh = (not cache) or cache.get("Phi") is None \
            or cache.get("gdupdate", 0) % self.dK == 0
        Phi, Omegas, cache = self.adjacencies_of(z, guides, sigma, cache)

        # PLANAR code (the planar state): real, [re; im] stacked. The transforms act on each
        # half; the energies pair them; the result is both halves scaled by one real factor.
        planar = self._is_planar_state(z)
        if planar and cross is not None:
            raise NotImplementedError("the cross branch takes a complex code, not a planar one")
        sq_mod = self._abs2_planar if planar else _abs2

        za = self.Walpha(z) if self.grouped else z
        if (planar and compile_glue.enabled() and self.grouped and self.joint_fused and guides
                and isinstance(Phi, PointwiseAdjacency)
                and all(isinstance(Om, WindowAdjacency) for Om in Omegas)):
            # the LGGS layout: the glue around the attention through compiled pure functions
            e_self, seqs = compile_glue.compiled(_glue_energy_pre)(
                za, [self._guide_alpha(g) for g in guides], self.nheads)
            outs = [Om.apply_seq(v) for Om, v in zip(Omegas, seqs)]
            self._check_fused_joint(z.new_empty(
                0, dtype=torch.complex128 if z.dtype == torch.float64 else torch.complex64))
            xi_a = compile_glue.compiled(_glue_envelope_post)(
                e_self, outs, self._offset_lses([Phi._lse] + [Om._lse for Om in Omegas]),
                self.nheads, self.eps)
            xi = self.beta_apply(xi_a)                  # the anchor: in _scale_planar_code
            return self._scale_planar_code(z, xi, self.tau(sigma, ref=z), dual), cache

        e_self = self.apply_gamma(Phi, sq_mod(za))
        terms = [self.apply_gamma(Om, sq_mod(self._guide_alpha(g)))
                 for Om, g in zip(Omegas, guides)]

        if self.joint_fused and terms:
            # the joint simplex, from each branch's own softmax and its log-sum-exp
            self._check_fused_joint(z if not planar else z.new_empty(
                0, dtype=torch.complex128 if z.dtype == torch.float64 else torch.complex64))
            energy = merge_joint([e_self] + terms,
                                 self._offset_lses([Phi._lse] + [Om._lse for Om in Omegas]),
                                 self.nheads)
        else:
            e_guide = None
            for term in terms:
                e_guide = term if e_guide is None else e_guide + term
            if e_guide is None:                   # a cross branch with no ordinary guide
                e_guide = torch.zeros_like(e_self)
            elif self.guide_blend == "additive":
                # each branch on its own simplex; the guides can only ADD energy
                e_guide = self._omega_map(z, sigma, self.guide_gain) * e_guide / len(terms)
            elif not self.joint_softmax:
                w = self._omega_map(z, sigma)
                e_self = w * e_self
                e_guide = (1.0 - w).abs() * e_guide
            energy = e_self + e_guide

        xi_a = torch.sqrt(energy + self.eps)
        xi = self.beta_apply(xi_a) if self.grouped else xi_a
        if cross is not None:
            if refresh or "Xi" not in cache:
                cache["Xi"] = self._cross_adjacency(cross["query"](), cross["guide"], sigma)
            ga = self.Walpha(cross["guide"]) if self.grouped else cross["guide"]
            xa = torch.sqrt(self.apply_gamma(cache["Xi"], _abs2(ga)) + self.eps)
            xi_x = self.beta_apply(xa) if self.grouped else xa
            xi = torch.sqrt(xi ** 2 + cross["weight"] * xi_x ** 2)
        if planar:
            # one fused kernel where expressible (models/clip_triton.py), as GroupThreshold;
            # DualCDL's anchor is applied there (inside the kernel)
            return self._scale_planar_code(z, xi, self.tau(sigma, ref=z), dual), cache
        xi = self._anchored(xi, z)                     # DualCDL's anchor (GroupThreshold); 0: off
        q = self.tau(sigma, ref=z) / (xi + self.eps)
        if dual:
            # z - z relu(1 - q) = z min(1, q): the clip in one pass
            return z * q.clamp_max(1.0), cache
        return z * F.relu(1.0 - q), cache

    # -- fused joint softmax: one self-check per process ----------------------
    @torch.no_grad()
    def _check_fused_joint(self, ref, size=None, tol=None):
        """Compare the fused joint energy with the gather one on a small random problem.

        Runs the first time a (backend, similarity, heads, windows) combination is used in a
        process and raises if they disagree: a silently different attention would train
        without complaint. Returns the relative error (None when skipped)."""
        key = (self.attn_backend, self.sim_fun, self.nheads, self.window, self.guide_window,
               ref.is_complex(), self.triton_materialize, self.self_sim)
        if key in _FUSED_JOINT_CHECKED or os.environ.get("IMMAP_SKIP_FUSED_CHECK") == "1":
            return None
        _FUSED_JOINT_CHECKED.add(key)
        tol = fused_check_tolerance() if tol is None else tol
        n = size or (max(self.window, self.guide_window) + 5)
        gen = torch.Generator(device="cpu").manual_seed(0)

        def rnd():
            t = torch.randn(1, self.M, n, n, generator=gen)
            if ref.is_complex():
                t = torch.complex(t, torch.randn(1, self.M, n, n, generator=gen))
            return t.to(device=ref.device, dtype=ref.dtype)

        z, g = rnd(), rnd()
        q, k_self, k_guides = self._project_qk(z, [g], None)
        vals = [_abs2(self.Walpha(z) if self.grouped else z), _abs2(self._guide_alpha(g))]

        branches = [self._fused_branch(q, k_self, self.window, sim=self.self_sim),
                    self._fused_branch(q, k_guides[0], self.guide_window)]
        outs = [self.apply_gamma(A, v) for A, v in zip(branches, vals)]
        fused = merge_joint(outs, [A._lse for A in branches], self.nheads)

        Phi, Omegas = self._gather_adjacencies(q, k_self, k_guides, (n, n), offsets=False)
        want = self.apply_gamma(Phi, vals[0]) + self.apply_gamma(Omegas[0], vals[1])
        err = float((fused - want).abs().max() / want.abs().max().clamp_min(1e-30))
        if not err < tol:
            raise RuntimeError(
                f"fused joint softmax ({self.attn_backend}, sim={self.sim_fun}, "
                f"heads={self.nheads}, windows {self.window}/{self.guide_window}) disagrees "
                f"with the gather backend: relative error {err:.2e} on a {n}x{n} check "
                f"(tolerance {tol:.0e}). "
                f"Use attn_backend='gather', or set IMMAP_SKIP_FUSED_CHECK=1 to run anyway.")
        print(f"[guided_prox] fused joint softmax self-check passed: {self.attn_backend} / "
              f"{self.sim_fun} vs gather, relative error {err:.1e} (tolerance {tol:.0e})")
        return err

    # -- subgradient ---------------------------------------------------------
    def subgradient(self, z, guide=None, sigma=None, cache=None, mode=None):
        """Moreau envelope `z - prox(z)`, always.

        `GroupThreshold`'s rigorous chain rule differentiates the group energy
        through Gamma; with a joint softmax the guide branch's weights depend on
        `z` through the SHARED denominator, so the same derivation picks up a
        cross term that has no counterpart in `mg_group.jl`.  Nothing in the
        LGGS family needs a subgradient (it is the V-cycle's FAS correction that
        does), so this stays the exact-and-cheap envelope rather than a
        half-derived formula that would silently be wrong inside a V-cycle.
        """
        zt, cache = self.forward(z, guide, sigma, cache)
        return z - zt, cache

    @torch.no_grad()
    def project_(self):
        super().project_()
        if self.omega is not None:
            self.omega.project_(lo=0.05, hi=0.95)
        if self.guide_gain is not None:
            self.guide_gain.project_(lo=0.0)

    def extra_repr(self):
        return (f"{super().extra_repr()}, guide_window={self.guide_window}, "
                f"guide_blend={self.guide_blend}, separate_guide_w={self.separate_guide_w}, "
                f"guide_key={self.guide_key}"
                + ("" if self.guide_logit is None
                   else f", guide_logits={self.guide_logit.shape[0]}"))


class GuidedFenchelProx(nn.Module):
    """`prox_{g*}(z, v) = z - prox_g(z, v)`, the guided `FenchelProx`.

    `models/prox.py::FenchelProx` cannot be reused directly: it calls
    `self.prox(z, sigma, cache)`, and the guided prox needs the guide in that
    slot.  The identity is the same one -- Moreau's -- and it is what turns
    guided group thresholding into guided group CLIPPING, which is the map the
    LPDS dual step applies (`fenchel(l.prox, (z + Ax, v, sigma), ...)` in
    `guided_lpds.jl`).
    """

    def __init__(self, prox):
        super().__init__()
        self.prox = prox

    def forward(self, z, guide=None, sigma=None, cache=None):
        # `z - prox(z)`, formed inside the prox as the clip itself
        return self.prox(z, guide, sigma, cache, dual=True)

    def subgradient(self, z, guide=None, sigma=None, cache=None):
        # d g* telescopes to the inner prox, exactly as in `FenchelProx`.
        return self.prox(z, guide, sigma, cache)

    @torch.no_grad()
    def project_(self):
        self.prox.project_()


def build_guided_prox(M, Mh=None, window=1, guide_window=None,
                      joint_softmax=True, dual=True, **kws):
    """The guided prox, wrapped in its Fenchel conjugate for LPDS by default.

    Unlike `models/prox.py::build_prox` there is no `window > 1` switch: a
    guided prox is always a group prox, and `window=1` is the LGGS setting
    (a single self neighbour competing against the guide window), not a request
    for soft-thresholding.
    """
    prox = GuidedGroupThreshold(M, Mh=Mh, window=window,
                                guide_window=guide_window,
                                joint_softmax=joint_softmax, **kws)
    return GuidedFenchelProx(prox) if dual else prox
