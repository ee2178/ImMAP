"""
GuideSplit -- unrolled primal-dual reconstruction with a SHARED LATENT and sparse contrast-specific
residuals (DRAFT, 2026-12-03; the objective, its derivation and the open design decisions are in
notes/guide_split_objective.md).

    min_{x, g, s}  1/2 ||E_t x - y_t||^2 (+ mu/2 ||E_g g - y_g||^2, joint recon)
                   + lam_t ||A_t x - K_t s||_1      the target's codes off the shared latent
                   + lam_g ||A_g g - K_g s||_1      the guide's codes off it: guide-only (fat)
                   + lam_s ||s||_1                  R(s), L1 in this draft

The guide is SPLIT implicitly: A_g g = K_g s + r_g, the residual r_g sparse. Only K_g s is shared
with the target. NCSR-LPDS is the r_g = 0 case (s = A_g w); MC-VarNet's common / unique split of
the reference is the idea, with L1 residuals instead of its squared coupling.

One sweep is Chambolle-Pock on L u = (A_t x - K_t s, A_g g - K_g s, s), spelled as LPDSLayer
spells it: a learned B ~ A^H and Kh ~ K^H (exact adjoints at init, untied after), steps that are
per-channel polynomials in the noise level, and the dual prox of an L1 = clipping:

    x+  = x - tau_x (E_t^H E_t x - y~_t + B_t z_t)
    g+  = g - tau_g (E_g^H E_g g - y~_g + B_g z_g)            joint only
    s+  = s - tau_s (z_s - Kh_t z_t - Kh_g z_g)
    (x, g, s)_bar = over-relaxed by theta
    z_t+ = clip(z_t + A_t x_bar - K_t s_bar)
    z_g+ = clip(z_g + A_g g_bar - K_g s_bar)                  guided: g = w fixed
    z_s+ = clip(z_s + s_bar)

Cold start from the NCSR end: s = Kh_g A_g g (= A_g g at init: the whole guide starts shared),
each dual the prox of its argument.

DRAFT SCOPE: one guide; R(s) = L1; K's 1x1; scalar-per-channel lam's; no gain field h. Joint
recon takes (y_g, E_g) explicitly -- the training loop's wiring (the guide's operator from the
side k-space, as JointLGGS) is not written yet. Not registered in models/__init__.py.
"""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn

from models.base import batched_projection, project_conv, set_weight
from models.components import Conv2d, ConvTranspose2d
from models.guided_prox import as_guide_list
from models.lpds import gram
from models.prox import Polynomial, build_prox
from operators.identity import Identity
from operators.padding import calc_pad_2d
from preprocessing.image import post_process, pre_process
from preprocessing.kspace import _pad_complex, kspace_post_process, kspace_pre_process
from solvers.eigen import power_method


class GuideSplitLayer(nn.Module):
    """One primal-dual sweep of the guide-split objective (module docstring).

    state = (x, g, s, z_t, z_g, z_s): x, g images (B, 1, H, W); s (B, Ms, h, w) the shared latent
    on the code grid; z_t, z_g (B, M, h, w), z_s (B, Ms, h, w) the duals. `joint`: g is a primal
    variable with its own data term; otherwise g is the given guide and never changes."""

    def __init__(self, M=64, Ms=None, P=7, stride=2, joint=False, lam_t0=1e-3, lam_g0=1e-2,
                 lam_s0=1e-3, tau0=0.5, tau_s0=0.5, theta0=0.0, degrees=0):
        super().__init__()
        self.M, self.Ms = int(M), int(Ms or M)
        self.P, self.stride, self.joint = int(P), int(stride), bool(joint)
        M, Ms = self.M, self.Ms
        self.A_t = Conv2d(1, M, P, stride=stride, bias=False, complex=True)
        self.B_t = ConvTranspose2d(M, 1, P, stride=stride, bias=False, complex=True)
        self.A_g = Conv2d(1, M, P, stride=stride, bias=False, complex=True)
        self.B_g = (ConvTranspose2d(M, 1, P, stride=stride, bias=False, complex=True)
                    if self.joint else None)
        # latent -> each contrast's codes, and their (untied) adjoints
        self.K_t, self.K_g = (Conv2d(Ms, M, 1, bias=False, complex=True) for _ in range(2))
        self.Kh_t, self.Kh_g = (Conv2d(M, Ms, 1, bias=False, complex=True) for _ in range(2))
        # dual proxes: clipping at the (noise-adaptive, per-channel) lam's
        self.prox_t = build_prox(M, dual=True, tau0=lam_t0, degrees=degrees)
        self.prox_g = build_prox(M, dual=True, tau0=lam_g0, degrees=degrees)
        self.prox_s = build_prox(Ms, dual=True, tau0=lam_s0, degrees=degrees)
        self.tau_x = Polynomial(1, degrees=degrees, tau0=tau0)
        self.tau_g = Polynomial(1, degrees=degrees, tau0=tau0) if self.joint else None
        self.tau_s = Polynomial(Ms, degrees=degrees, tau0=tau_s0)
        self.theta = Polynomial(1, degrees=degrees, tau0=theta0)

    # -- initialisation -----------------------------------------------------------------------
    @torch.no_grad()
    def init_filters(self, weight=None):
        """A_t = A_g = one dictionary, B = A^H; K = I and Kh = I (Ms = M; else a truncated
        identity): the net starts at the NCSR end, the whole guide shared."""
        if weight is None:
            weight = torch.randn(self.M, 1, self.P, self.P, dtype=torch.complex64)
        for A in (self.A_t, self.A_g):
            set_weight(A, weight)
        for B in (self.B_t, self.B_g):
            if B is not None:
                set_weight(B, weight.conj())
        eye = torch.eye(self.M, self.Ms, dtype=torch.complex64)
        for K in (self.K_t, self.K_g):
            set_weight(K, eye[:, :, None, None])
        for Kh in (self.Kh_t, self.Kh_g):
            set_weight(Kh, eye.T.conj()[:, :, None, None])
        return weight

    @torch.no_grad()
    def spectral_normalize(self, size=64, num_iter=100):
        """Scale every A / B by one factor so ||A_t B_t|| = 1 (LPDSLayer's normalization)."""
        L = power_method(lambda x: self.B_t(self.A_t(x)),
                         torch.rand(1, 1, size, size, dtype=torch.complex64),
                         num_iter=num_iter, verbose=False)[0]
        scale = float(np.sqrt(np.abs(L)))
        for m in (self.A_t, self.B_t, self.A_g, self.B_g):
            if m is not None:
                set_weight(m, m.weight / scale)
        return L

    @torch.no_grad()
    def project_(self):
        for m in (self.A_t, self.B_t, self.A_g, self.B_g):
            if m is not None:
                project_conv(m)
        for t in (self.tau_x, self.tau_g, self.tau_s):
            if t is not None:
                t.project_(lo=0.0)
        self.theta.project_(lo=0.0, hi=1.0)

    # -- forward ------------------------------------------------------------------------------
    def cold_start(self, y_t, g, sigma=None):
        x = y_t
        s = self.Kh_g(self.A_g(g))
        z_t, _ = self.prox_t(self.A_t(x) - self.K_t(s), sigma, None)
        z_g, _ = self.prox_g(self.A_g(g) - self.K_g(s), sigma, None)
        z_s, _ = self.prox_s(s, sigma, None)
        return x, g, s, z_t, z_g, z_s

    def forward(self, state, y_t, E_t=None, sigma=None, y_g=None, E_g=None):
        x, g, s, z_t, z_g, z_s = state
        tau_x, th = self.tau_x(sigma, ref=x), self.theta(sigma, ref=x)
        x_new = x - tau_x * (gram(E_t, x) - y_t + self.B_t(z_t))
        if self.joint:
            if y_g is None:
                raise ValueError("a joint GuideSplitLayer needs the guide's y~_g (and E_g)")
            g_new = g - self.tau_g(sigma, ref=g) * (gram(E_g, g) - y_g + self.B_g(z_g))
        else:
            g_new = g
        s_new = s - self.tau_s(sigma, ref=s) * (z_s - self.Kh_t(z_t) - self.Kh_g(z_g))
        x_bar = x_new + th * (x_new - x)
        g_bar = g_new + th * (g_new - g) if self.joint else g
        s_bar = s_new + th * (s_new - s)
        z_t, _ = self.prox_t(z_t + self.A_t(x_bar) - self.K_t(s_bar), sigma, None)
        z_g, _ = self.prox_g(z_g + self.A_g(g_bar) - self.K_g(s_bar), sigma, None)
        z_s, _ = self.prox_s(z_s + s_bar, sigma, None)
        return x_new, g_new, s_new, z_t, z_g, z_s


class GuideSplitNet(nn.Module):
    """K untied GuideSplitLayer sweeps (DRAFT). forward(y, guide, E, sigma) -> (x_hat, state),
    as NCSRLPDSNet; joint recon instead passes the guide's measurement (y_g, E_g) and gets the
    guide's reconstruction back too: (x_hat, state, g_hat)."""

    guided = True
    guide_domain = "image"

    def __init__(self, K=10, M=64, Ms=None, P=7, s=2, joint=False, lam_t0=1e-3, lam_g0=1e-2,
                 lam_s0=1e-3, tau0=0.5, tau_s0=0.5, theta0=0.0, degrees=0, preproc="kspace",
                 spectral_init=True):
        super().__init__()
        if preproc not in ("kspace", "image"):
            raise ValueError(f"preproc must be 'kspace' or 'image', got {preproc!r}")
        self.K, self.joint, self.preproc, self.pad_stride = int(K), bool(joint), preproc, int(s)
        proto = GuideSplitLayer(M, Ms, P=P, stride=s, joint=joint, lam_t0=lam_t0, lam_g0=lam_g0,
                                lam_s0=lam_s0, tau0=tau0, tau_s0=tau_s0, theta0=theta0,
                                degrees=degrees)
        proto.init_filters()
        if spectral_init:
            proto.spectral_normalize()
        self.layers = nn.ModuleList([proto] + [copy.deepcopy(proto) for _ in range(self.K - 1)])

    def _pre(self, y, E):
        if E is None:
            E = Identity()
        if self.preproc == "kspace":
            y_tilde, E, params = kspace_pre_process(y, E, self.pad_stride)
            return y_tilde, E, params, kspace_post_process
        x_adj = y if isinstance(E, Identity) else E.adjoint(y)
        y_tilde, params = pre_process(x_adj, self.pad_stride)
        return y_tilde, E, params, (lambda x, p: post_process(x, list(p)))

    def _prep_guide(self, guide, ref):
        """One guide, mean-subtracted and padded onto y~'s grid (as NCSRLPDSNet)."""
        gs = as_guide_list(guide)
        if len(gs) != 1:
            raise ValueError(f"GuideSplitNet (draft) takes one guide, got {len(gs)}")
        w = gs[0].to(ref.dtype)
        w = w - w.mean(dim=(-3, -2, -1), keepdim=True)
        pad = calc_pad_2d(*w.shape[-2:], self.pad_stride)
        if any(pad):
            w = _pad_complex(w, pad)
        if w.shape[-2:] != ref.shape[-2:]:
            raise ValueError(f"guide grid {tuple(w.shape[-2:])} != measurement grid "
                             f"{tuple(ref.shape[-2:])}")
        return w

    def forward(self, y, guide=None, E=None, sigma=None, y_g=None, E_g=None, state=None):
        y_t, E_t, params, post = self._pre(y, E)
        if self.joint:
            if y_g is None:
                raise ValueError("a joint GuideSplitNet needs the guide's measurement y_g, E_g")
            yg_t, E_g, params_g, post_g = self._pre(y_g, E_g)
            g0 = yg_t
        else:
            if guide is None:
                raise ValueError("a guided GuideSplitNet needs the guide image")
            yg_t, g0 = None, self._prep_guide(guide, y_t)
        if state is None:
            state = self.layers[0].cold_start(y_t, g0, sigma)
        for layer in self.layers:
            state = layer(state, y_t, E_t, sigma, y_g=yg_t, E_g=E_g)
        x_hat = post(state[0], params)
        if self.joint:
            return x_hat, state, post_g(state[1], params_g)
        return x_hat, state

    @torch.no_grad()
    def project(self):
        with batched_projection():
            for layer in self.layers:
                layer.project_()

    def extra_repr(self):
        n = sum(p.numel() for p in self.parameters())
        L = self.layers[0]
        return (f"K={self.K}, M={L.M}, Ms={L.Ms}, joint={self.joint}, preproc={self.preproc}, "
                f"params={n}")
