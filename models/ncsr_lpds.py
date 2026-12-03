"""
NCSR-LPDS -- guided LPDS with a non-local CENTRALIZED sparse prior (prototype, 2026-11-23).

LGGS lets the guide decide WHICH codes are pooled into a group ENERGY (a threshold on |z|).
This net instead lets the target's neighbours and the guide PREDICT the code's VALUE and puts
the sparsity on what is left over, as NCSR (Dong et al. 2013) does -- the "shared value" row of
DualCDL/group/priors.tex (eq. ncsr / ncsrdual), with the guide added as a second key/value set:

    g(x) = || beta (.) ( A x - [Gamma_zz  Gamma_zw] [A x ; v] ) + (1 - beta) (.) A x ||_{1,lam}
         = || (I - beta Gamma_zz) A x  -  beta Gamma_zw v ||_{1,lam},      v = A_g w

beta in [0, 1] per channel (beta = 0: plain LPDS), w the guide image, A_g the guide's own
analysis conv (initialised as a copy of A). Gamma = [Gamma_zz Gamma_zw] is one windowed
attention under ONE softmax over the self window and every guide window, and it is COMPLEX:

    Gamma_ri = P_ri * omega_ri,   P = joint-softmax( |k_i^H q_r| - 1/2 |k_i|^2 ),
                                  omega_ri = sign(k_i^H q_r)                    (pidistance + transport)

so a matched neighbour's code is turned into the query's phase before it is averaged (complex
codes of a shifted / differently-phased pattern agree up to a phase per pixel, which LGGS never
had to care about because it pools |.|^2). The weights act on every channel of a head alike.

The sweep: with Gamma held fixed, g is lam ||K x - b||_1, K = (I - beta Gamma_zz) A, b =
beta Gamma_zw v, and LPDS's dual prox of g* (f*(z) = <z, b> + box) is a SHIFTED clip:

    x+ = x - tau (E^H E x - y~ + B (I - beta Gamma_zz)^H z)
    xb = x+ + theta (x+ - x)
    z+ = clip_lam( z + (I - beta Gamma_zz) A xb - beta Gamma_zw v )

Gamma is built at the start of a layer from the current estimate's code A x (the pilot; NCSR
builds its means from the previous estimate), and reused for `dK` layers. The guide enters
ONLY through b and the weights -- an offset of the dual variable, never added to x.

Leave-one-out (`include_center=False`, default): the self window omits the pixel itself.
With it, a matched pixel predicts itself and the penalty on it can vanish (beta P_rr -> 1).

COST / MEMORY. Prototype: everything is gathered offset by offset with `torch.roll` (periodic
windows, as the circulant kernels), no materialised (B, M, W^2, H, W) tensor, and the weights
built under activation checkpointing (recomputed in the backward). Two backends:

  fused (CUDA + triton; `FUSED`, default "auto")  models/circulant_window.py's kernels, the ones
      LGGS's triton_materialize path uses. A complex Gamma on complex codes is two REAL window
      applies on [re | im] (channel chunks of <= 128): Gamma x = (A_r x_r - A_i x_i) +
      i (A_r x_i + A_i x_r); Gamma^H x is the kernel's transpose with the sign of A_i flipped.
      The weights' Re / Im (k^H q) and |k|^2 come from the window-dot kernel. Nothing of size
      (M, W^2, H, W) is touched per offset.
  roll (CPU, and the reference)  an offset loop over torch.roll with a hand-written backward
      (`_WindowApply`). 2026-11-23: at knee size this ran 22 s / step on the GPU -- every
      offset materialised a rolled copy of the 169-channel code, ~200 per apply, 3 applies per
      layer, 30 layers, x3 for the backward; 86% of the time was the applies.

Windows are always FULL (win x win, the kernels' layout); leave-one-out is the centre's score
set to -inf, so its weight is exactly 0.
"""

from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from models import compile_glue
from models.base import batched_projection, project_conv, set_weight
from models.guided_prox import as_guide_list
from models.lpds import gram
from models.prox import Polynomial
from operators.identity import Identity
from operators.padding import calc_pad_2d
from preprocessing.image import post_process, pre_process
from preprocessing.kspace import _pad_complex, kspace_post_process, kspace_pre_process
from solvers.eigen import power_method
from models.components import Conv2d, ConvTranspose2d


# ---------------------------------------------------------------------------------------------
# windowed (periodic) application of a complex adjacency
# ---------------------------------------------------------------------------------------------
def window_offsets(win, include_center=True):
    """[(dy, dx)] of a win x win window, row-major; the centre dropped unless `include_center`."""
    p = int(win) // 2
    return tuple((dy, dx) for dy in range(-p, p + 1) for dx in range(-p, p + 1)
                 if include_center or (dy, dx) != (0, 0))


def _shift(t, o):
    """(S_o t)_r = t_{r + o}, periodic in the last two axes."""
    return torch.roll(t, shifts=(-o[0], -o[1]), dims=(-2, -1)) if o != (0, 0) else t


def _unshift(t, o):
    """S_o^{-1} = S_{-o} = S_o^H."""
    return torch.roll(t, shifts=(o[0], o[1]), dims=(-2, -1)) if o != (0, 0) else t


def _apply(G, x, offsets):
    """y_r = sum_o G[:, :, o, r] x_{r+o}.  G (B, h, K, H, W), x (B, h, c, H, W)."""
    y = torch.zeros_like(x)
    for j, o in enumerate(offsets):
        y = y + G[:, :, j, None] * _shift(x, o)
    return y


def _apply_adjoint(G, x, offsets):
    """y = Gamma^H x:  y_a = sum_o conj(G[:, :, o, a - o]) x_{a - o}."""
    y = torch.zeros_like(x)
    for j, o in enumerate(offsets):
        y = y + _unshift(G[:, :, j, None].conj() * x, o)
    return y


class _WindowApply(torch.autograd.Function):
    """Gamma x (adjoint=False) or Gamma^H x (adjoint=True), saving only (G, x).

    PyTorch's complex convention (grads are dL/d conj): for y = G S_o x,
    dx = Gamma^H dy, dG_o = sum_c dy conj(S_o x); for y = Gamma^H x, dx = Gamma dy,
    dG_o = sum_c conj(S_o dy) x."""

    @staticmethod
    def forward(ctx, G, x, offsets, adjoint):
        ctx.save_for_backward(G, x)
        ctx.offsets, ctx.adjoint = offsets, adjoint
        with torch.no_grad():
            return (_apply_adjoint if adjoint else _apply)(G, x, offsets)

    @staticmethod
    def backward(ctx, gy):
        G, x = ctx.saved_tensors
        offs, adj = ctx.offsets, ctx.adjoint
        gG = gx = None
        with torch.no_grad():
            if ctx.needs_input_grad[1]:
                gx = (_apply if adj else _apply_adjoint)(G, gy, offs)
            if ctx.needs_input_grad[0]:
                if adj:
                    parts = [(_shift(gy, o).conj() * x).sum(dim=2) for o in offs]
                else:
                    parts = [(gy * _shift(x, o).conj()).sum(dim=2) for o in offs]
                gG = torch.stack(parts, dim=2)
        return gG, gx, None, None


# -- the fused backend (models/circulant_window.py) ---------------------------------------
from models import circulant_window as cw          # noqa: E402

#: True: always the fused path (on the CPU that is circulant_window's torch reference, which
#: is how the tests check it); False: always the roll path; "auto": fused on CUDA with triton.
FUSED = "auto"
_CHUNK = 128                                        # the apply kernel's channel limit


def _fused(t):
    if FUSED == "auto":
        return t.is_cuda and cw.HAVE_TRITON and not cw.FORCE_REFERENCE
    return bool(FUSED)


def _to_seq(x):
    """(B, h, c, H, W) complex -> (B h, H W, 2c) real, [re | im] channel-last."""
    B, h, c, H, W = x.shape
    return torch.cat([x.real, x.imag], 2).reshape(B * h, 2 * c, H * W).transpose(1, 2).contiguous()


def _real_apply(P, v, H, W, win, transpose):
    """circulant_window.window_apply in channel chunks the kernel takes."""
    outs = [cw.window_apply(P, v[..., i:i + _CHUNK], H, W, win, transpose)
            for i in range(0, v.shape[-1], _CHUNK)]
    return outs[0] if len(outs) == 1 else torch.cat(outs, -1)


def _fused_apply(G, x, win, adjoint):
    B, h, K, H, W = G.shape
    c = x.shape[2]
    Pr = G.real.reshape(B * h, K, H * W)
    Pi = G.imag.reshape(B * h, K, H * W)
    v = _to_seq(x)
    Ar = _real_apply(Pr, v, H, W, win, adjoint)           # [A_r x_r | A_r x_i]
    Ai = _real_apply(Pi, v, H, W, win, adjoint)           # [A_i x_r | A_i x_i]
    if adjoint:                                           # conj(G)^T
        re, im = Ar[..., :c] + Ai[..., c:], Ar[..., c:] - Ai[..., :c]
    else:
        re, im = Ar[..., :c] - Ai[..., c:], Ar[..., c:] + Ai[..., :c]
    return torch.complex(re, im).transpose(1, 2).reshape(B, h, c, H, W)


#: the fused path's apply: True = one complex pass per call, reading G and x in place
#: (circulant_window.complex_window_apply, 2026-12-01); False = the earlier two real passes on
#: [re | im] channel-last copies in <= 128-channel chunks (_fused_apply). Same map, same
#: gradients; only the floating-point summation order differs.
COMPLEX_KERNEL = True


def _fused_apply_c(G, x, win, adjoint):
    """One complex pass on a channel-last copy of x (the kernel's gather layout): one copy in,
    one out, against _fused_apply's [re | im] split, per-chunk copies and recombination."""
    B, h, K, H, W = G.shape
    c = x.shape[2]
    xs = x.reshape(B * h, c, H * W).transpose(1, 2).contiguous()       # (B h, HW, c)
    out = cw.complex_window_apply(G.reshape(B * h, K, H * W), xs, H, W, win, adjoint)
    return out.transpose(1, 2).reshape(B, h, c, H, W)


# ---------------------------------------------------------------------------------------------
# COMPILED GLUE (2026-12-01; models/compile_glue.py, `training.guided_compile`): the elementwise
# work and layout copies between the convs and the window kernels, as pure functions of REAL
# views (torch.view_as_real: a trailing (re, im) axis -- inductor's complex support is partial),
# so that torch.compile fuses each into one kernel, forward and backward. Used by
# NCSRLPDSLayer.run on the fused complex path when compile_glue is on; the eager code is the
# same map (tests/test_ncsr_lpds.py checks it, under aot_eager).
#   codes   (B, M, H, W, 2)       channel-major, as the convs make them
#   cl      (B h, H W, M / h, 2)  channel-last per head, the window kernels' value layout
# ---------------------------------------------------------------------------------------------
def _glue_to_cl(t, h):
    """code -> channel-last per head (the copy the kernel's gather needs)."""
    B, M, H, W, _ = t.shape
    return (t.reshape(B, h, M // h, H * W, 2).transpose(2, 3)
            .reshape(B * h, H * W, M // h, 2).contiguous())


def _glue_from_cl(o, B, H, W):
    """channel-last per head -> code."""
    Bh, HW, c, _ = o.shape
    h = Bh // B
    return o.reshape(B, h, HW, c, 2).transpose(2, 3).reshape(B, h * c, H, W, 2)


def _glue_scale_to_cl(z, beta, h):
    """beta z, channel-last: the adjoint apply's input."""
    return _glue_to_cl(z * beta.unsqueeze(-1), h)


def _glue_kh_post(z, gz, H, W):
    """(I - beta Gamma_zz)^H z = z - Gamma_zz^H (beta z), back in the code layout."""
    return (z - _glue_from_cl(gz, z.shape[0], H, W)).contiguous()


def _glue_dual(z, a, gs, gg, beta, lam, H, W, eps):
    """z+ = clip_lam(z + a - beta (Gamma_zz a + sum_g Gamma_zw,g v_g)), a = A x_bar: the dual
    update and its clip in one pass (NCSRLPDSLayer.clip, in real arithmetic)."""
    B = z.shape[0]
    g = _glue_from_cl(gs, B, H, W)
    for t in gg:
        g = g + _glue_from_cl(t, B, H, W)
    u = z + a - beta.unsqueeze(-1) * g
    mag = torch.sqrt(u[..., 0] * u[..., 0] + u[..., 1] * u[..., 1])
    scale = torch.clamp(lam / (mag + eps), max=1.0)
    return (u * scale.unsqueeze(-1)).contiguous()


def _glue_dual_p(z, a, pred, beta, lam, eps):
    """z+ = clip_lam(z + a - beta pred), pred the prior's whole prediction of the code (self +
    guide, already mapped back by W_o): the value-bottleneck / shared-guide sweep's dual update."""
    u = z + a - beta.unsqueeze(-1) * pred
    mag = torch.sqrt(u[..., 0] * u[..., 0] + u[..., 1] * u[..., 1])
    scale = torch.clamp(lam / (mag + eps), max=1.0)
    return (u * scale.unsqueeze(-1)).contiguous()

def _cl_apply(G, xs, win, adjoint):
    """Gamma (or Gamma^H) on a channel-last value tensor xs (B h, HW, c) complex -> the same."""
    B, h, K, H, W = G.shape
    return cw.complex_window_apply(G.reshape(B * h, K, H * W), xs, H, W, win, adjoint)


def glue_active(z):
    """Is the compiled-glue sweep in force for this code? (fused complex path + compile on)"""
    return (compile_glue.enabled() and COMPLEX_KERNEL and _fused(z)
            and z.dtype == torch.complex64)


def window_apply(G, x, offsets, adjoint=False, win=None):
    """Gamma x, or Gamma^H x. `win`: the full window the offsets are (enables the fused path)."""
    if win is not None and _fused(x):
        if COMPLEX_KERNEL:
            return _fused_apply_c(G, x, int(win), bool(adjoint))
        return _fused_apply(G, x, int(win), bool(adjoint))
    return _WindowApply.apply(G, x, tuple(offsets), bool(adjoint))


def _dot_ref(x, y, H, W, win):
    """(B, K, HW): <x_j, y_{j+o}> over the channels, offset by offset (torch reference)."""
    return torch.stack([(x * cw._nb(y, dr, dc, H, W)).sum(-1) for dr, dc in cw._offsets(win)],
                       dim=1)


class _WindowDot(torch.autograd.Function):
    """S[o, j] = <x_j, y_{j+o}> (real, channel-last (B, HW, C)). dx = A(g) y, dy = A(g)^T x."""

    @staticmethod
    def forward(ctx, x, y, H, W, win):
        x, y = x.contiguous(), y.contiguous()
        ctx.save_for_backward(x, y)
        ctx.cfg = (H, W, win)
        if cw._use_kernel(x):                     # channel chunks, as the apply kernel takes
            return sum(cw._launch_dot(x[..., i:i + _CHUNK].contiguous(),
                                      y[..., i:i + _CHUNK].contiguous(), H, W, win)
                       for i in range(0, x.shape[-1], _CHUNK))
        return _dot_ref(x, y, H, W, win)

    @staticmethod
    def backward(ctx, g):
        x, y = ctx.saved_tensors
        H, W, win = ctx.cfg
        g = g.contiguous()
        dx = _real_apply(g, y, H, W, win, False) if ctx.needs_input_grad[0] else None
        dy = _real_apply(g, x, H, W, win, True) if ctx.needs_input_grad[1] else None
        return dx, dy, None, None, None


def _branch_scores_fused(q, k, win, eps):
    """`_branch_scores` from three window dots: Re k^H q, Im k^H q, |k|^2."""
    B, h, d, H, W = q.shape
    K = int(win) ** 2
    qs, ks = _to_seq(q), _to_seq(k)                       # [qr | qi], [kr | ki]
    qj = torch.cat([qs[..., d:], -qs[..., :d]], -1)       # [qi | -qr]
    re = _WindowDot.apply(qs, ks, H, W, win)              # sum kr qr + ki qi
    im = _WindowDot.apply(qj, ks, H, W, win)              # sum kr qi - ki qr
    kk = _WindowDot.apply(torch.ones_like(ks), ks.pow(2), H, W, win)    # sum |k|^2, 2d wide
    mag = torch.sqrt(re ** 2 + im ** 2 + eps)
    shape = (B, h, K, H, W)
    return ((mag - 0.5 * kk).reshape(shape),
            torch.complex(re / mag, im / mag).reshape(shape))


# ---------------------------------------------------------------------------------------------
# the complex joint adjacency [Gamma_zz Gamma_zw]
# ---------------------------------------------------------------------------------------------
def _branch_scores(q, k, offsets, eps):
    """For every offset: pidistance score |k^H q| - 1/2 |k|^2 and the transport phasor
    sign(k^H q). q, k (B, h, d, H, W) complex -> two (B, h, K, H, W)."""
    s, w = [], []
    for o in offsets:
        ks = _shift(k, o)
        ip = (ks.conj() * q).sum(dim=2)                       # k^H q
        mag = torch.sqrt(ip.real ** 2 + ip.imag ** 2 + eps)   # smooth |k^H q|
        s.append(mag - 0.5 * (ks.real ** 2 + ks.imag ** 2).sum(dim=2))
        w.append(ip / mag)
    return torch.stack(s, dim=2), torch.stack(w, dim=2)


def joint_adjacency(q, k_self, k_guides, self_offsets, guide_offsets, eps=1e-8,
                    mask_center=False):
    """[G_self, G_guide_1, ...]: complex weights P * omega under one softmax over all of them.
    Full windows; `mask_center`: the self branch's centre gets weight 0 (leave-one-out)."""
    branches = [(k_self, self_offsets)] if len(self_offsets) else []
    branches += [(k, guide_offsets) for k in k_guides]

    def scores_of(k, offs):
        if _fused(q):
            return _branch_scores_fused(q, k, int(round(len(offs) ** 0.5)), eps)
        return _branch_scores(q, k, offs, eps)

    scores, phases = map(list, zip(*[scores_of(k, offs) for k, offs in branches]))
    if mask_center and len(self_offsets):
        c = len(self_offsets) // 2                        # (0, 0) of a full window
        keep = torch.ones(len(self_offsets), dtype=torch.bool, device=q.device)
        keep[c] = False
        scores[0] = scores[0].masked_fill(~keep.view(1, 1, -1, 1, 1), float("-inf"))
    P = torch.softmax(torch.cat(scores, dim=2), dim=2)
    G = P.to(phases[0].dtype) * torch.cat(phases, dim=2)
    # contiguous once here, so no apply copies its branch's weights again (dK applies each)
    return tuple(g.contiguous() for g in torch.split(G, [len(o) for _, o in branches], dim=2))


class NCSRAttention(nn.Module):
    """q = W_theta(A x), k_self = W_phi(A x), k_g = W_phi^g(A_g w), all divided by sqrt(rho),
    shared by every layer; rho noise-adaptive per head.

    The W's are COMPLEX 1x1 transforms M -> Mh (LGGS's are real): a channel of the features can
    then be any phase-rotated mix of the code's subbands, so the similarity and the transport
    phase omega = sign(k^H q) are learned phase relations, not only the codes' own phases.
    All start as the same semi-orthogonal matrix (W W^H = I).

    separate_guide_w: the guide's keys get their OWN W_phi^g (untied per contrast, as LGGS's
    option of the same name); otherwise the guide's codes go through the target's W_phi. W_theta
    (the query) is the target's either way.

    VALUE BOTTLENECK (`value_channels` = Mv, 2026-12-01). None: the attention averages the codes
    themselves (M channels). Mv: it averages W_v u (Mv channels) and maps the average back with
    W_o (Mv -> M), both complex and shared by every layer, as attention's value / output heads:

        Gamma u  ->  W_o Gamma W_v u,     Gamma^H z  ->  W_v^H Gamma^H W_o^H z

    -- still linear in the code, so the prior's adjoint is exact. The window sums then move Mv
    channels, not M (~M / Mv cheaper). W_v starts semi-orthogonal (W_v W_v^H = I), W_o = W_v^H,
    so W_o W_v is the orthogonal projection onto Mv of the code's directions. The guide's codes
    go through the same W_v (their own conv A_g has already put them in the code's space).

    The *_cl maps work on CHANNEL-LAST per-head values (B h, HW, Mv / h), the window kernels'
    layout: with the bottleneck the projection itself writes that layout (one einsum, no
    transpose copy); without it they are the plain transposes."""

    def __init__(self, M, Mh=16, nheads=1, window=7, guide_window=11, include_center=False,
                 rho0=1.0, degrees=0, checkpoint=True, separate_guide_w=False,
                 value_channels=None):
        super().__init__()
        if M % nheads or Mh % nheads:
            raise ValueError(f"M={M} and Mh={Mh} must both divide into nheads={nheads}")
        Mv = None if value_channels is None else int(value_channels)
        if Mv is not None and (Mv < 1 or Mv > M or Mv % nheads):
            raise ValueError(f"value_channels={Mv} must be in [1, M={M}] and divide into "
                             f"nheads={nheads}")
        self.M, self.Mh, self.nheads, self.Mv = int(M), int(Mh), int(nheads), Mv
        self.window, self.guide_window = int(window), int(guide_window)
        self.include_center = bool(include_center)
        self.separate_guide_w = bool(separate_guide_w)
        # full windows (the kernels' layout); leave-one-out masks the centre's score. A 1x1
        # leave-one-out self window is empty: the guide branches alone.
        self.mask_center = not self.include_center and self.window > 1
        self.self_offsets = (() if self.window == 1 and not self.include_center
                             else window_offsets(self.window, True))
        self.guide_offsets = window_offsets(self.guide_window, True)
        pix = lambda: Conv2d(M, Mh, 1, bias=False, complex=True)        # noqa: E731
        self.Wtheta, self.Wphi = pix(), pix()
        self.Wphi_g = pix() if self.separate_guide_w else None
        with torch.no_grad():                                  # semi-orthogonal, all equal
            Q, _ = torch.linalg.qr(torch.randn(M, Mh, dtype=torch.complex64))
            W0 = Q.conj().T.reshape(Mh, M, 1, 1).contiguous()  # rows orthonormal: W W^H = I
            for W in (self.Wtheta, self.Wphi, self.Wphi_g):
                if W is not None:
                    set_weight(W, W0.clone())
        if Mv is not None:
            with torch.no_grad():
                Qv, _ = torch.linalg.qr(torch.randn(M, Mv, dtype=torch.complex64))
            self.Wv = nn.Parameter(Qv.conj().T.contiguous())   # (Mv, M), W_v W_v^H = I
            self.Wo = nn.Parameter(Qv.clone().contiguous())    # (M, Mv) = W_v^H
        else:
            self.Wv = self.Wo = None
        self.rho = Polynomial(nheads, degrees=degrees, tau0=rho0)
        self.checkpoint = bool(checkpoint)
        self.eps = 1e-8

    @property
    def guide_Wphi(self):
        """The transform the guide's keys go through: W_phi^g when untied, else W_phi."""
        return self.Wphi if self.Wphi_g is None else self.Wphi_g

    def heads(self, t):
        B, C, H, W = t.shape
        return t.reshape(B, self.nheads, C // self.nheads, H, W)

    # -- values, channel-major (B, ., H, W) -------------------------------------------------
    def val_in(self, u):
        """W_v u (identity without the bottleneck)."""
        return u if self.Wv is None else torch.einsum("vm,bmhw->bvhw", self.Wv, u)

    def val_in_h(self, p):
        """W_v^H p."""
        return p if self.Wv is None else torch.einsum("vm,bvhw->bmhw", self.Wv.conj(), p)

    def val_out(self, p):
        """W_o p."""
        return p if self.Wo is None else torch.einsum("mv,bvhw->bmhw", self.Wo, p)

    def val_out_h(self, z):
        """W_o^H z."""
        return z if self.Wo is None else torch.einsum("mv,bmhw->bvhw", self.Wo.conj(), z)

    # -- values, channel-last per head (B h, HW, c): the window kernels' layout ---------------
    def _to_heads_cl(self, t):
        """(B, HW, C) channel-last -> (B h, HW, C / h)."""
        B, HW, C = t.shape
        h = self.nheads
        if h == 1:
            return t.contiguous()
        return t.reshape(B, HW, h, C // h).transpose(1, 2).reshape(B * h, HW, C // h)

    def _from_heads_cl(self, t, B):
        """(B h, HW, c) -> (B, HW, h c)."""
        Bh, HW, c = t.shape
        h = Bh // B
        return t if h == 1 else t.reshape(B, h, HW, c).transpose(1, 2).reshape(B, HW, h * c)

    def vin_cl(self, u, scale=None):
        """W_v (scale u) as channel-last values; `scale` (1, M, 1, 1) real is folded into the
        projection when there is one."""
        B, M, H, W = u.shape
        u3 = u.reshape(B, M, H * W)
        if self.Wv is None:
            t = (u3 if scale is None else u3 * scale.reshape(1, M, 1)).transpose(1, 2)
        else:
            Wv = self.Wv if scale is None else self.Wv * scale.reshape(1, M).to(self.Wv.dtype)
            t = torch.einsum("vm,bmn->bnv", Wv, u3)
        return self._to_heads_cl(t)

    def vout_h_cl(self, z, scale=None):
        """W_o^H (scale z) as channel-last values (the adjoint sum's input)."""
        B, M, H, W = z.shape
        z3 = z.reshape(B, M, H * W)
        if self.Wo is None:
            t = (z3 if scale is None else z3 * scale.reshape(1, M, 1)).transpose(1, 2)
        else:
            Wh = self.Wo.conj()
            if scale is not None:
                Wh = Wh * scale.reshape(M, 1).to(Wh.dtype)
            t = torch.einsum("mv,bmn->bnv", Wh, z3)
        return self._to_heads_cl(t)

    def vout_from_cl(self, t, B, H, W):
        """W_o (channel-last values) -> a code (B, M, H, W)."""
        t = self._from_heads_cl(t, B)
        if self.Wo is None:
            return t.transpose(1, 2).reshape(B, -1, H, W)
        return torch.einsum("mv,bnv->bmn", self.Wo, t).reshape(B, self.M, H, W)

    def vin_h_from_cl(self, t, B, H, W):
        """W_v^H (channel-last values) -> a code (B, M, H, W)."""
        t = self._from_heads_cl(t, B)
        if self.Wv is None:
            return t.transpose(1, 2).reshape(B, -1, H, W)
        return torch.einsum("vm,bnv->bmn", self.Wv.conj(), t).reshape(B, self.M, H, W)

    # -- the weights -----------------------------------------------------------------------
    def _features(self, u, v_guides, sigma):
        sq = torch.sqrt(self.rho(sigma, ref=u.real).clamp_min(0) + self.eps)     # (., h, ., .)
        sq = sq.repeat_interleave(self.Mh // self.nheads, dim=1)
        q = self.heads(self.Wtheta(u) / sq)
        k = self.heads(self.Wphi(u) / sq)
        kg = [self.heads(self.guide_Wphi(v) / sq) for v in v_guides]
        return q, k, kg

    def forward(self, u, v_guides, sigma=None, use_checkpoint=None):
        """The weights [G_self, G_1, ...] for the code u (B, M, H, W) and guide codes v_g.
        `use_checkpoint`: None = self.checkpoint; False when the caller already checkpoints the
        whole layer (NCSRLPDSNet(checkpoint_layers=True))."""
        q, k, kg = self._features(u, v_guides, sigma)
        so, go, eps, mc = self.self_offsets, self.guide_offsets, self.eps, self.mask_center

        def build(q, k, *kg):
            return joint_adjacency(q, k, list(kg), so, go, eps, mask_center=mc)

        ck = self.checkpoint if use_checkpoint is None else bool(use_checkpoint)
        if ck and torch.is_grad_enabled():
            return checkpoint(build, q, k, *kg, use_reentrant=False)
        return build(q, k, *kg)

    @torch.no_grad()
    def project_(self):
        self.rho.project_(lo=0.0)

    def extra_repr(self):
        return (f"complex W, separate_guide_w={self.separate_guide_w}"
                + (f", value_channels={self.Mv}" if self.Mv is not None else ""))


def fast_path(z):
    """The fused complex kernel path, on channel-last values (the window kernels' layout)."""
    return COMPLEX_KERNEL and _fused(z) and z.dtype == torch.complex64


# ---------------------------------------------------------------------------------------------
class NCSRLPDSLayer(nn.Module):
    """One primal-dual sweep with the centralized prior. Per layer: A, B, A_g (unless the net
    shares one), tau, theta, lam, beta. The attention transforms live in the net (shared), passed
    in at call time."""

    def __init__(self, C, M, P=7, stride=2, lam0=1e-3, tau0=0.5, theta0=0.0, beta0=0.5,
                 degrees=0, prox_degrees=None, guide_conv=True):
        super().__init__()
        self.C, self.M, self.P, self.stride = int(C), int(M), int(P), int(stride)
        self.analysis = Conv2d(C, M, P, stride=stride, bias=False, complex=True)
        self.synthesis = ConvTranspose2d(M, C, P, stride=stride, bias=False, complex=True)
        self.guide_analysis = (Conv2d(C, M, P, stride=stride, bias=False, complex=True)
                               if guide_conv else None)
        self.tau = Polynomial(C, degrees=degrees, tau0=tau0)
        self.theta = Polynomial(C, degrees=degrees, tau0=theta0)
        self.lam = Polynomial(M, degrees=degrees if prox_degrees is None else prox_degrees,
                              tau0=lam0)
        self.beta = Polynomial(M, degrees=0, tau0=beta0)

    # -- init / constraints ----------------------------------------------------------------
    @torch.no_grad()
    def init_filters(self):
        w = torch.randn(self.M, self.C, self.P, self.P, dtype=torch.complex64)
        set_weight(self.analysis, w)
        set_weight(self.synthesis, w.conj())

    @torch.no_grad()
    def spectral_normalize(self, size=64, num_iter=100):
        w = self.analysis.weight
        x0 = torch.rand(1, self.C, size, size, dtype=w.dtype)
        L = power_method(lambda x: self.synthesis(self.analysis(x)), x0, num_iter=num_iter)[0]
        s = float(math.sqrt(abs(L)))
        set_weight(self.analysis, self.analysis.weight / s)
        set_weight(self.synthesis, self.synthesis.weight / s)

    @torch.no_grad()
    def copy_guide_conv_(self):
        if self.guide_analysis is not None:
            set_weight(self.guide_analysis, self.analysis.weight.clone())

    @torch.no_grad()
    def project_(self):
        for conv in (self.analysis, self.synthesis, self.guide_analysis):
            if conv is not None:
                project_conv(conv)
        self.tau.project_(lo=0.0)
        self.theta.project_(lo=0.0, hi=1.0)
        self.lam.project_(lo=0.0)
        self.beta.project_(lo=0.0, hi=1.0)

    # -- pieces (eager; channel-major codes) ------------------------------------------------
    @staticmethod
    def clip(z, lam, eps=1e-12):
        """Projection onto |z_m| <= lam_m, elementwise (complex modulus)."""
        return z * torch.clamp(lam / (z.abs() + eps), max=1.0)

    @staticmethod
    def _gamma(G, p, attn, offsets, win, adjoint=False):
        """Gamma p (or Gamma^H p) on channel-major values p (B, c, H, W)."""
        return window_apply(G, attn.heads(p), offsets, adjoint=adjoint, win=win).reshape(p.shape)

    def _K(self, u, Gs, attn, beta):
        """(I - beta W_o Gamma_zz W_v) u, on the code u."""
        if not attn.self_offsets:
            return u
        g = self._gamma(Gs, attn.val_in(u), attn, attn.self_offsets, attn.window)
        return u - beta * attn.val_out(g)

    def _KH(self, z, Gs, attn, beta):
        """(I - beta W_o Gamma_zz W_v)^H z = z - W_v^H Gamma_zz^H W_o^H (beta z)."""
        if not attn.self_offsets:
            return z
        g = self._gamma(Gs, attn.val_out_h(beta * z), attn, attn.self_offsets, attn.window,
                        adjoint=True)
        return z - attn.val_in_h(g)

    @classmethod
    def guide_pred(cls, Gg, v, attn):
        """p_g = W_o sum_g Gamma_zw,g W_v v_g: what the guide predicts for the code."""
        g = 0
        for G, vg in zip(Gg, v):
            g = g + cls._gamma(G, attn.val_in(vg), attn, attn.guide_offsets, attn.guide_window)
        return attn.val_out(g)

    def _offset(self, Gg, v, attn, beta):
        """b = beta p_g, the dual offset (beta W_o sum_g Gamma_zw,g W_v v_g)."""
        return beta * self.guide_pred(Gg, v, attn) if v else 0

    @staticmethod
    def guide_pred_fast(Gg, v, attn):
        """guide_pred on the fused path: channel-last values, one W_o for every guide."""
        B, _, H, W = v[0].shape
        acc = 0
        for G, vg in zip(Gg, v):
            acc = acc + _cl_apply(G, attn.vin_cl(vg), attn.guide_window, False)
        return attn.vout_from_cl(acc, B, H, W)

    def adjacency(self, x, guides, attn, sigma, cache, dK):
        """(G_self, [G_guide], v): rebuilt from this layer's code of x every dK layers."""
        v = [self.guide_analysis(w) for w in guides]          # this layer's A_g, every layer
        n = cache.get("n", 0)
        cache["n"] = n + 1
        if "G" not in cache or n % dK == 0:
            cache["G"] = self.build_adjacency(x, v, attn, sigma)
        G = cache["G"]
        return G[0], list(G[1:]), v

    def build_adjacency(self, x, v, attn, sigma, use_checkpoint=None):
        """G = (G_self or None, G_guide_1, ...) from this layer's code of x."""
        Gs = attn(self.analysis(x), v, sigma, use_checkpoint=use_checkpoint)
        return tuple(Gs) if attn.self_offsets else (None, *Gs)

    # -- forward -------------------------------------------------------------------------
    def run(self, state, y_tilde, guides, attn, E=None, sigma=None, G=None,
            use_checkpoint=None, v=None):
        """One sweep with its adjacency EXPLICIT. -> (state, G).

        G = (G_self or None, G_guide_1, ..., G_guide_n) as given, or -- G None -- built here
        from this layer's code of x (a refresh layer). `v`: the guides' codes from the net's
        SHARED conv A_g (shared_guide_conv); then G also carries, last, the guide's prediction
        p_g = W_o sum Gamma_zw W_v v, built with the weights and reused until the next refresh
        (each layer scales it by its own beta). Without `v`, this layer's own A_g makes the
        codes and p_g is formed every layer. No hidden state: a pure function of its tensor
        arguments and the weights, so NCSRLPDSNet can checkpoint it."""
        beta = self.beta()
        x = y_tilde if state is None else state[0]
        shared = v is not None
        if not shared:
            if self.guide_analysis is None:
                raise ValueError("this layer has no guide conv (the net shares one): pass v")
            v = [self.guide_analysis(w) for w in guides]      # this layer's A_g, every layer
        fast = fast_path(x if state is None else state[1])
        if G is None:
            G = self.build_adjacency(x, v, attn, sigma, use_checkpoint)
            if shared:
                G = G + ((self.guide_pred_fast(list(G[1:]), v, attn) if fast and v
                          else self.guide_pred(list(G[1:]), v, attn) if v else None),)
        n_g = len(G) - 1 - int(shared)
        Gs, Gg = G[0], list(G[1:1 + n_g])
        p_g = G[-1] if shared else None

        if state is None:                                      # cold start: x = y~
            a = self.analysis(x)
            pg = p_g if shared else (self.guide_pred(Gg, v, attn) if v else 0)
            u = self._K(a, Gs, attn, beta) - beta * pg
            return (x, self.clip(u, self.lam(sigma, ref=u.real))), G

        z = state[1]
        tau, theta = self.tau(sigma, ref=x.real), self.theta(sigma, ref=x.real)
        if Gs is not None and fast:
            if attn.Mv is None and not shared and glue_active(z):
                return self._run_glue(x, z, y_tilde, v, Gs, Gg, attn, E, sigma, beta, tau,
                                      theta), G
            return self._run_fast(x, z, y_tilde, v, Gs, Gg, p_g, attn, E, sigma, beta, tau,
                                  theta), G
        residual = gram(E, x) - y_tilde + self.synthesis(self._KH(z, Gs, attn, beta))
        x_new = x - tau * residual
        x_bar = x_new + theta * (x_new - x)
        pg = p_g if shared else (self.guide_pred(Gg, v, attn) if v else 0)
        u = z + self._K(self.analysis(x_bar), Gs, attn, beta) - beta * pg
        return (x_new, self.clip(u, self.lam(sigma, ref=u.real))), G

    def _run_fast(self, x, z, y_tilde, v, Gs, Gg, p_g, attn, E, sigma, beta, tau, theta):
        """The sweep on the fused path with the value maps writing / reading the kernels'
        channel-last layout directly (attn.*_cl): the same map as the eager sweep. The final
        dual update and clip are one compiled kernel when compile_glue is on."""
        B, _, H, W = z.shape
        gz = _cl_apply(Gs, attn.vout_h_cl(z, beta), attn.window, True)
        kh = z - attn.vin_h_from_cl(gz, B, H, W)
        residual = gram(E, x) - y_tilde + self.synthesis(kh)
        x_new = x - tau * residual
        x_bar = x_new + theta * (x_new - x)
        a = self.analysis(x_bar)
        acc = _cl_apply(Gs, attn.vin_cl(a), attn.window, False)
        if p_g is None:                          # this layer's guide codes: one W_o for all
            for Gw, vg in zip(Gg, v):
                acc = acc + _cl_apply(Gw, attn.vin_cl(vg), attn.guide_window, False)
        pred = attn.vout_from_cl(acc, B, H, W)
        if p_g is not None:
            pred = pred + p_g
        lam = self.lam(sigma, ref=a.real)
        if compile_glue.enabled():
            rv = torch.view_as_real
            z_new = torch.view_as_complex(compile_glue.compiled(_glue_dual_p)(
                rv(z), rv(a), rv(pred.contiguous()), beta, lam, 1e-12))
        else:
            z_new = self.clip(z + a - beta * pred, lam)
        return x_new, z_new

    def _run_glue(self, x, z, y_tilde, v, Gs, Gg, attn, E, sigma, beta, tau, theta):
        """The sweep above with its glue compiled (module COMPILED GLUE): the same map. The
        window kernels and convs run as in eager; between them, one fused kernel each.
        (No value bottleneck, per-layer guide conv: the setting the fused transposes are for.)"""
        cg = compile_glue.compiled
        rv, cv = torch.view_as_real, torch.view_as_complex
        h = attn.nheads
        H, W = z.shape[-2:]
        zr = rv(z)
        gz = _cl_apply(Gs, cv(cg(_glue_scale_to_cl)(zr, beta, h)), attn.window, True)
        kh = cv(cg(_glue_kh_post)(zr, rv(gz), H, W))
        residual = gram(E, x) - y_tilde + self.synthesis(kh)
        x_new = x - tau * residual
        x_bar = x_new + theta * (x_new - x)
        a = self.analysis(x_bar)
        ar = rv(a)
        to_cl = cg(_glue_to_cl)
        gs = _cl_apply(Gs, cv(to_cl(ar, h)), attn.window, False)
        gg = tuple(rv(_cl_apply(Gw, cv(to_cl(rv(vg), h)), attn.guide_window, False))
                   for Gw, vg in zip(Gg, v))
        lam = self.lam(sigma, ref=a.real)
        z_new = cv(cg(_glue_dual)(zr, ar, rv(gs), gg, beta, lam, H, W, 1e-12))
        return x_new, z_new

    def forward(self, state, y_tilde, guides, attn, E=None, sigma=None, cache=None, dK=1):
        """`run` with the adjacency carried in `cache` (rebuilt when its layer count is a
        multiple of dK) -- the layer-by-layer interface (this layer's own guide conv)."""
        cache = {} if cache is None else cache
        n = cache.get("n", 0)
        cache["n"] = n + 1
        G = None if ("G" not in cache or n % dK == 0) else cache["G"]
        state, cache["G"] = self.run(state, y_tilde, guides, attn, E=E, sigma=sigma, G=G)
        return state, cache


# ---------------------------------------------------------------------------------------------
def _load_acs_transfer(spec):
    """NCSRLPDSNet(acs_guide=spec)'s frozen transfer: build_transfer(params) with the checkpoint's
    params and weights when spec["ckpt"] exists, else spec["params"] (untrained weights, to be
    filled by this net's own state dict). A norm="mask" net is refused: its scales need the
    anatomy mask, which the reconstruction net does not have at test time."""
    import os
    from models.contrast_transfer import build_transfer
    ck = spec.get("ckpt")
    sd = None
    if ck and os.path.exists(ck):
        c = torch.load(ck, map_location="cpu", weights_only=False)
        params, sd = dict(c["params"]), c["model_state_dict"]
    elif spec.get("params"):
        params = dict(spec["params"])
    else:
        raise FileNotFoundError(f"acs_guide: no checkpoint at {ck!r} and no 'params'")
    if params.get("norm", "image") != "image":
        raise ValueError(f"acs_guide: the transfer's norm is {params.get('norm')!r}; only "
                         f"norm='image' nets run inside a recon net (no anatomy mask there)")
    net = build_transfer(params)
    if sd is not None:
        net.load_state_dict(sd)
    for q in net.parameters():
        q.requires_grad_(False)
    return net.eval()


class NCSRLPDSNet(nn.Module):
    """K untied NCSR-LPDS sweeps, guided by one or more fully-sampled guide images.

    Takes and returns what LGGSNet does: forward(y, guide, E, sigma) -> (x_hat, (x, z)),
    complex, `preproc="kspace"` for reconstruction. Every layer's code is complex (no planar
    state), the attention transforms are shared, A / B / A_g / steps / lam / beta per layer.

    beta0 = 0 starts as (untied) LPDSNet with a dual offset of zero: the guide's influence is
    then learned from nothing, but the attention gets no gradient until beta moves.

    separate_guide_w: the guide's keys through their own complex W_phi^g (per contrast), not
    the target's W_phi; starts equal, so an untrained net is the tied one (NCSRAttention).

    checkpoint_layers (2026-12-01): each layer is recomputed in the backward instead of keeping
    its intermediates (torch.utils.checkpoint, non-reentrant), so a training step holds only
    the layer boundaries -- (x, z) per layer and the adjacencies -- plus one layer's working
    set: ~1.7 GB per layer at the knee cell otherwise. The output and the gradients are the
    same (the same kernels run again on the same inputs); a step costs ~one more forward.
    The adjacency is passed between layers as explicit tensors (NCSRLPDSLayer.run), never
    through a mutable cache, so a recomputed layer sees exactly what it saw the first time.

    value_channels (2026-12-01): the attention averages an Mv-channel projection of the code and
    maps it back (NCSRAttention, VALUE BOTTLENECK); None = the full code (the original net).

    shared_guide_conv (2026-12-01): ONE guide analysis conv A_g for the whole net instead of
    one per layer (initialised as layer 0's A). The guide's codes v = A_g w are then made once
    per forward, and its prediction p_g = W_o sum Gamma_zw W_v v once per attention refresh
    (every dK layers); each layer scales p_g by its own beta. The attention's guide keys come
    from the same v. False = a conv per layer (the original net).

    acs_guide (2026-12-03): a FROZEN ACS-calibrated contrast transfer (models/contrast_transfer.py
    AcsContrastTransfer / AcsBridgeTransfer, trained by scripts/acs_transfer.py) whose output is
    APPENDED to the guides: [PD guide, T(PD guide)]. T sees the guide and, from this forward's own
    y and E, x_acs = E^H(c y) and w_acs = E^H(c E w) (c: the `acs_lines` centre columns) --
    exactly what acs_transfer.py trained it on -- on the native grid (E's Truncate), and its
    output is embedded back onto E's grid. The joint softmax then weighs the image's own window,
    the PD guide and the transferred guide per location, so the net never has to trust the
    transfer. A dict {"ckpt": path, "params": {...}, "acs_lines": int | None,
    "center_frac": float | None}: the params come from the checkpoint when it exists, else from
    "params" (the weights then come with this net's state dict). Both guides share A_g and
    W_phi^g (shared_guide_conv / separate_guide_w are per net, not per guide). None: the net as
    before.
    """

    guided = True
    guide_domain = "image"

    def __init__(self, K=30, M=64, C=1, P=7, s=2, Mh=16, nheads=1, window=7, guide_window=11,
                 include_center=False, lam0=1e-3, tau0=0.5, theta0=0.0, beta0=0.5, rho0=1.0,
                 degrees=0, prox_degrees=None, dK=5, preproc="kspace", spectral_init=True,
                 checkpoint=True, guided=True, separate_guide_w=False,
                 checkpoint_layers=False, value_channels=None, shared_guide_conv=False,
                 acs_guide=None):
        super().__init__()
        if C != 1:
            raise ValueError("NCSRLPDSNet: C = 1 (a coil-combined complex image) only")
        if preproc not in ("kspace", "image"):
            raise ValueError(f"preproc must be 'kspace' or 'image', got {preproc!r}")
        self.K, self.M, self.C, self.P, self.s = int(K), int(M), int(C), int(P), int(s)
        self.dK, self.preproc, self.pad_stride = int(dK), preproc, int(s)
        self.guided = bool(guided)
        self.checkpoint_layers = bool(checkpoint_layers)
        self.shared_guide_conv = bool(shared_guide_conv)
        self.attn = NCSRAttention(M, Mh=Mh, nheads=nheads, window=window,
                                  guide_window=guide_window, include_center=include_center,
                                  rho0=rho0, degrees=degrees if prox_degrees is None
                                  else prox_degrees, checkpoint=checkpoint,
                                  separate_guide_w=separate_guide_w,
                                  value_channels=value_channels)
        proto = NCSRLPDSLayer(C, M, P=P, stride=s, lam0=lam0, tau0=tau0, theta0=theta0,
                              beta0=beta0, degrees=degrees, prox_degrees=prox_degrees,
                              guide_conv=not self.shared_guide_conv)
        proto.init_filters()
        if spectral_init:
            proto.spectral_normalize()
        proto.copy_guide_conv_()
        self.guide_analysis = None
        if self.shared_guide_conv:
            self.guide_analysis = Conv2d(C, M, P, stride=s, bias=False, complex=True)
            with torch.no_grad():
                set_weight(self.guide_analysis, proto.analysis.weight.clone())
        self.layers = nn.ModuleList([proto] + [copy.deepcopy(proto) for _ in range(self.K - 1)])
        self.acs_transfer, self.acs_guide = None, None
        if acs_guide is not None:
            self.acs_guide = dict(acs_guide)
            self.acs_transfer = _load_acs_transfer(self.acs_guide)

    def train(self, mode=True):
        super().train(mode)
        if self.acs_transfer is not None:
            self.acs_transfer.eval()                      # frozen: always in eval mode
        return self

    @torch.no_grad()
    def _acs_transferred(self, y, E, guide):
        """T(w) on E's image grid, from the first guide and this measurement's ACS."""
        from models.contrast_transfer import acs_images
        from operators.truncate import Truncate
        from physics.mask import resolve_acs_lines
        w = as_guide_list(guide)[0]
        lines = resolve_acs_lines(y.shape[-1], self.acs_guide.get("acs_lines"),
                                  self.acs_guide.get("center_frac"))
        xa, wa = acs_images(y, E, w, lines)
        last = E.ops[-1] if hasattr(E, "ops") else None
        if isinstance(last, Truncate):
            crop, embed = last.forward, last.adjoint
        else:
            crop = embed = (lambda t: t)                  # noqa: E731
        return embed(self.acs_transfer(crop(w), crop(xa), crop(wa)))

    def _prep_guides(self, guide, ref):
        """Each guide mean-subtracted on its own and padded onto y~'s grid (as LGGSNet)."""
        out = []
        for w in as_guide_list(guide):
            w = w.to(ref.dtype)
            w = w - w.mean(dim=(-3, -2, -1), keepdim=True)
            pad = calc_pad_2d(*w.shape[-2:], self.pad_stride)
            if any(pad):
                w = _pad_complex(w, pad)
            if w.shape[-2:] != ref.shape[-2:]:
                raise ValueError(f"guide grid {tuple(w.shape[-2:])} != measurement grid "
                                 f"{tuple(ref.shape[-2:])}")
            out.append(w)
        return out

    def forward(self, y, guide=None, E=None, sigma=None, state=None):
        if E is None:
            E = Identity()
        if self.guided and self.acs_transfer is not None and guide is not None:
            # before kspace_pre_process replaces E: the transfer sees the measurement's own grid
            guide = as_guide_list(guide) + [self._acs_transferred(y, E, guide)]
        if self.preproc == "kspace":
            y_tilde, E, params = kspace_pre_process(y, E, self.pad_stride)
            post = kspace_post_process
        else:
            x_adj = y if isinstance(E, Identity) else E.adjoint(y)
            y_tilde, params = pre_process(x_adj, self.pad_stride)
            post = lambda x, p: post_process(x, list(p))     # noqa: E731
        guides = self._prep_guides(guide, y_tilde) if self.guided else []
        # the shared conv's guide codes: once per forward
        v = [self.guide_analysis(w) for w in guides] if self.shared_guide_conv else None
        ck = self.checkpoint_layers and torch.is_grad_enabled()
        G = None
        for i, layer in enumerate(self.layers):
            if i % self.dK == 0:                       # a refresh layer builds its adjacency
                G = None
            if ck:
                state, G = self._checkpointed(layer, state, y_tilde, guides, E, sigma, G, v)
            else:
                state, G = layer.run(state, y_tilde, guides, self.attn, E=E, sigma=sigma, G=G,
                                     v=v)
        x, z = state
        return post(x, params), (x, z)

    def _checkpointed(self, layer, state, y_tilde, guides, E, sigma, G, v=None):
        """layer.run under a non-reentrant checkpoint. Every tensor that changes between
        layers -- x, z and the adjacency (with the shared guide's prediction) -- is an ARGUMENT
        (or, on a refresh layer, an output), so the recompute is the same computation; y~, the
        guides, their shared codes v, E and sigma are fixed for the whole forward. The
        attention's own checkpoint is off inside (the layer's covers it)."""
        build = G is None

        def f(x, z, *g):
            st = None if x is None else (x, z)
            (xn, zn), Gn = layer.run(st, y_tilde, guides, self.attn, E=E, sigma=sigma,
                                     G=None if build else g, use_checkpoint=False, v=v)
            return (xn, zn, *Gn) if build else (xn, zn)

        x, z = (None, None) if state is None else state
        out = checkpoint(f, x, z, *(() if build else G), use_reentrant=False)
        return (out[0], out[1]), (tuple(out[2:]) if build else G)

    @torch.no_grad()
    def project(self):
        with batched_projection():
            for layer in self.layers:
                layer.project_()
            if self.guide_analysis is not None:
                project_conv(self.guide_analysis)
            self.attn.project_()

    def extra_repr(self):
        a = self.attn
        return (f"K={self.K}, M={self.M}, s={self.s}, Mh={a.Mh}, heads={a.nheads}, "
                f"window={a.window}{'' if a.include_center else ' (LOO)'}, "
                f"guide_window={a.guide_window}, dK={self.dK}"
                + (f", value_channels={a.Mv}" if a.Mv is not None else "")
                + (", shared_guide_conv" if self.shared_guide_conv else "")
                + (", checkpoint_layers" if self.checkpoint_layers else ""))
