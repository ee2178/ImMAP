"""
GuideSplit -- unrolled primal-dual reconstruction with a SHARED LATENT and sparse contrast-specific
residuals (2026-12-03; the objective, its derivation and the design decisions are in
notes/guide_split_objective.md).

    min_{x, g, s}  1/2 ||E_t x - y_t||^2 (+ mu/2 ||E_g g - y_g||^2, joint recon)
                   + lam_t ||A_t x - K_t s||_1      the target's codes off the shared latent
                   + lam_g ||A_g g - K_g s||_1      the guide's codes off it: guide-only (fat)
                   + R(s)                           a GUIDED GROUP THRESHOLD on the latent

The guide is SPLIT implicitly: A_g g = K_g s + r_g, the residual r_g sparse; only K_g s is shared
with the target. NCSR-LPDS is the r_g = 0 case (s = A_g w); MC-VarNet's common / unique split of
the reference is the idea, with L1 residuals instead of its squared coupling.

K: A 1x1 ATTENTION (the user's 2026-12-03 choice). At each pixel the latent's own vector is the
only key, competing against "nothing" (a softmax with a sink = a sigmoid gate):

    K_c s = a_c (.) W_c (h_c (.) s),  a_c = sigmoid(rho_c (|k^H q| - |k|^2 / 2) / sqrt(Mh) + b_c)
    q = W_q A_c c (the contrast's current code), k = W_k s (the latent)     (pidistance, NCSR's)

so the shared part reaches a contrast only where that contrast's current codes and the latent
agree; W_c is a learned 1x1 complex map latent -> codes. One gate per head (nheads groups of the
M code channels). a is built from the sweep's incoming iterate and held fixed within the sweep,
so K_c is linear there and its adjoint is exact in form: Kh_c z = conj(h_c) (.) Wh_c (a_c (.) z),
Wh_c learned (W_c^H at init, untied after -- as LPDS's B and A). rho0 = 0 and b0 = 4: an untrained
K is ~W (a ~ 0.98 everywhere), the NCSR end.

LOW-RANK LATENT (Ms < M, 2026-12-03): LGGS does its nonlocal work in an Mh-dim projection of the
code (W_theta, W_phi, W_alpha: M -> Mh; W_beta^T back to M) while the code and its dual stay M;
NCSR-LPDS's value bottleneck (W_v, W_o) does the same for its attention. Here the latent itself
lives there: Wh_c compresses M -> Ms (W_alpha's role), W_c expands Ms -> M (W_beta^T's), so s,
its dual, its update and R(s) all cost Ms channels, and the four 1x1 maps M Ms instead of M^2.
Only what fits in Ms directions can be shared; the rest of each contrast is its sparse residual.
k_Mh None keys the gate on s itself (the latent is already small); only the query is projected.

R(s): LGGS's GUIDED GROUP THRESHOLD (models/guided_prox.py), on the latent's dual: s's group
energies pooled over a self window (1x1, as LGGS) and a guide window (15x15) whose keys come from
the guide projected into the latent, v = Wh_g A_g w. Its W's are shared by every layer (as LGGS).

PER-SCAN CONTRAST CALIBRATION (`acs_cal`, optional): h_t = the RATIO-IMAGE GAIN of the guide onto
the target fitted on this measurement's ACS band (models/contrast_transfer.py::local_gain on
x_acs = E^H(c y), w_acs = E^H(c E w)), carried to the code grid, and h_eff = 1 + beta_l (h_t - 1)
per layer (beta0 = 1). K_t then maps the latent through the scan's own PD -> PDFS gain. No trained
transfer net; h_g = 1. Without acs_cal, h = 1.

One sweep (Chambolle-Pock on L u = (A_t x - K_t s, A_g g - K_g s, s)):

    x+  = x - tau_x (E_t^H E_t x - y~_t + B_t z_t)
    g+  = g - tau_g (E_g^H E_g g - y~_g + B_g z_g)            joint only
    s+  = s - tau_s (z_s - Kh_t z_t - Kh_g z_g)
    (x, g, s)_bar = over-relaxed by theta
    z_t+ = clip(z_t + A_t x_bar - K_t s_bar)
    z_g+ = clip(z_g + A_g g_bar - K_g s_bar)                  guided: g = w fixed
    z_s+ = GGT*(z_s + s_bar ; v)                              the guided group threshold's dual

Cold start from the NCSR end: s = Wh_g A_g g (= A_g g at init), each dual the prox of its argument.

Scope: one guide; joint recon takes (y_g, E_g) explicitly (the training loop's wiring -- the
guide's operator from the side k-space, as JointLGGS -- is not written). The trainer's guided
recon runs it as any guided net: forward(y, guide, E, sigma) -> (x_hat, state).
"""

from __future__ import annotations

import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from models.base import batched_projection, project_conv, set_weight
from models.components import Conv2d, ConvTranspose2d
from models.guided_prox import as_guide_list, build_guided_prox
from models.lpds import gram
from models.prox import Polynomial, build_prox
from operators.identity import Identity
from operators.padding import calc_pad_2d
from preprocessing.image import post_process, pre_process
from preprocessing.kspace import _pad_complex, kspace_post_process, kspace_pre_process
from solvers.eigen import power_method


class Gate1x1(nn.Module):
    """The 1x1 attention's weight a (B, nheads, h, w) in (0, 1): the latent's key against the
    contrast's query at the same pixel, pidistance, against a sink (a sigmoid).

    Mh None: the key IS the latent (k = s, already low-dimensional when Ms < M) and only the
    query is projected, M -> Ms; the heads split the latent's channels. Otherwise both are
    projected to nheads x Mh."""

    def __init__(self, M, Ms, Mh=32, nheads=1, rho0=0.0, bias0=4.0):
        super().__init__()
        self.nheads = int(nheads)
        self.direct = Mh is None
        if self.direct:
            if Ms % self.nheads:
                raise ValueError(f"Ms = {Ms} must divide into {nheads} gate heads")
            self.Mh = Ms // self.nheads
            self.Wq = Conv2d(M, Ms, 1, bias=False, complex=True)   # init_filters: W^H
            self.Wk = None
        else:
            self.Mh = int(Mh)
            self.Wq = Conv2d(M, self.nheads * self.Mh, 1, bias=False, complex=True)
            self.Wk = Conv2d(Ms, self.nheads * self.Mh, 1, bias=False, complex=True)
            with torch.no_grad():                    # W_q = W_k on matched channels at init
                w = torch.randn(self.nheads * self.Mh, max(M, Ms), dtype=torch.complex64)
                w = w / math.sqrt(max(M, Ms))
                set_weight(self.Wq, w[:, :M, None, None])
                set_weight(self.Wk, w[:, :Ms, None, None])
        self.rho = nn.Parameter(torch.full((self.nheads,), float(rho0)))
        self.bias = nn.Parameter(torch.full((self.nheads,), float(bias0)))

    def forward(self, code, s):
        B, _, h, w = s.shape
        q = self.Wq(code).view(B, self.nheads, self.Mh, h, w)
        k = (s if self.direct else self.Wk(s)).view(B, self.nheads, self.Mh, h, w)
        sim = (k.conj() * q).sum(2).abs() - 0.5 * k.abs().pow(2).sum(2)
        sim = sim / math.sqrt(self.Mh)
        return torch.sigmoid(self.rho.view(1, -1, 1, 1) * sim + self.bias.view(1, -1, 1, 1))


def _heads(a, z):
    """a (B, nheads, h, w) over z's channels in nheads equal groups."""
    nh = a.shape[1]
    if nh == 1:
        return a * z
    B, M, h, w = z.shape
    return (a.unsqueeze(2) * z.view(B, nh, M // nh, h, w)).view(B, M, h, w)


class GuideSplitLayer(nn.Module):
    """One primal-dual sweep of the guide-split objective (module docstring).

    state = (x, g, s, z_t, z_g, z_s): x, g images (B, 1, H, W); s (B, Ms, h, w) the shared latent
    on the code grid; z_t, z_g (B, M, h, w), z_s (B, Ms, h, w) the duals. `joint`: g is a primal
    variable with its own data term; otherwise g is the given guide and never changes.
    `prox_kws`: the guided group threshold's (LGGS's: Mh, window, guide_window, sim_fun, dK, ...).
    """

    def __init__(self, M=64, Ms=None, P=7, stride=2, joint=False, lam_t0=1e-3, lam_g0=1e-2,
                 lam_s0=1e-3, tau0=0.5, tau_s0=0.5, theta0=0.0, degrees=0, prox_degrees=None,
                 k_Mh=32, k_heads=1, prox_kws=None):
        super().__init__()
        self.M, self.Ms = int(M), int(Ms or M)
        self.P, self.stride, self.joint = int(P), int(stride), bool(joint)
        M, Ms = self.M, self.Ms
        if M % int(k_heads):
            raise ValueError(f"M = {M} must divide into k_heads = {k_heads} gate groups")
        pdeg = int(degrees if prox_degrees is None else prox_degrees)
        self.A_t = Conv2d(1, M, P, stride=stride, bias=False, complex=True)
        self.B_t = ConvTranspose2d(M, 1, P, stride=stride, bias=False, complex=True)
        self.A_g = Conv2d(1, M, P, stride=stride, bias=False, complex=True)
        self.B_g = (ConvTranspose2d(M, 1, P, stride=stride, bias=False, complex=True)
                    if self.joint else None)
        # K = gate x W (latent -> each contrast's codes); Kh = Wh x gate (the adjoints, untied).
        # Ms < M: W expands the low-rank latent as LGGS's W_beta^T does, Wh compresses as W_alpha
        self.W_t, self.W_g = (Conv2d(Ms, M, 1, bias=False, complex=True) for _ in range(2))
        self.Wh_t, self.Wh_g = (Conv2d(M, Ms, 1, bias=False, complex=True) for _ in range(2))
        self.gate_t = Gate1x1(M, Ms, Mh=k_Mh, nheads=k_heads)
        self.gate_g = Gate1x1(M, Ms, Mh=k_Mh, nheads=k_heads)
        self.cal_beta = nn.Parameter(torch.ones(()))   # h_eff = 1 + beta (h - 1), with acs_cal
        # dual proxes: clipping for the two residuals, the guided group threshold for R(s)
        self.prox_t = build_prox(M, dual=True, tau0=lam_t0, degrees=pdeg)
        self.prox_g = build_prox(M, dual=True, tau0=lam_g0, degrees=pdeg)
        kws = dict(prox_kws or {})
        Mh, window = min(int(kws.pop("Mh", 64)), Ms), kws.pop("window", 1)
        guide_window = kws.pop("guide_window", 15)
        joint_softmax = kws.pop("joint_softmax", True)
        kws.setdefault("tau0", lam_s0)
        kws.setdefault("degrees", pdeg)
        self.prox_s = build_guided_prox(Ms, Mh=Mh, window=window, guide_window=guide_window,
                                        joint_softmax=joint_softmax, dual=True, **kws)
        self.tau_x = Polynomial(1, degrees=degrees, tau0=tau0)
        self.tau_g = Polynomial(1, degrees=degrees, tau0=tau0) if self.joint else None
        self.tau_s = Polynomial(Ms, degrees=degrees, tau0=tau_s0)
        self.theta = Polynomial(1, degrees=degrees, tau0=theta0)

    # -- initialisation -----------------------------------------------------------------------
    @torch.no_grad()
    def init_filters(self, weight=None):
        """A_t = A_g = one dictionary, B = A^H. Ms = M: W = Wh = I, so with the gates ~1 the net
        starts at the NCSR end, the whole guide shared. Ms < M: W_t = W_g = Q, Wh = Q^H with Q
        (M x Ms) semi-orthogonal (LGGS's W_alpha / W_beta init): s0 = Q^H A_g w, the guide's
        codes projected onto Ms directions; what lies outside starts in the guide residual. A
        direct-key gate's query starts as Q^H too (the query and the key in the same frame)."""
        if weight is None:
            weight = torch.randn(self.M, 1, self.P, self.P, dtype=torch.complex64)
        for A in (self.A_t, self.A_g):
            set_weight(A, weight)
        for B in (self.B_t, self.B_g):
            if B is not None:
                set_weight(B, weight.conj())
        if self.Ms == self.M:
            Q = torch.eye(self.M, dtype=torch.complex64)
        else:
            Q, _ = torch.linalg.qr(torch.randn(self.M, self.Ms, dtype=torch.complex64))
        for W in (self.W_t, self.W_g):
            set_weight(W, Q[:, :, None, None])
        for Wh in (self.Wh_t, self.Wh_g):
            set_weight(Wh, Q.T.conj()[:, :, None, None])
        for gate in (self.gate_t, self.gate_g):
            if gate.direct:
                set_weight(gate.Wq, Q.T.conj()[:, :, None, None])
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
        if hasattr(self.prox_s, "project_"):
            self.prox_s.project_()

    # -- the K maps ---------------------------------------------------------------------------
    def _h(self, h):
        return None if h is None else 1 + self.cal_beta * (h - 1)

    def K(self, W, a, s, h=None):
        return _heads(a, W(s if h is None else h * s))

    def Kh(self, Wh, a, z, h=None):
        out = Wh(_heads(a, z))
        return out if h is None else h.conj() * out

    def guide_latent(self, g):
        """The guide in the latent, for R(s)'s guide window: v = Wh_g A_g g."""
        return [self.Wh_g(self.A_g(g))]

    # -- forward ------------------------------------------------------------------------------
    def cold_start(self, y_t, g, sigma=None, h=None, cache=None):
        x, Ag, Ax = y_t, self.A_g(g), self.A_t(y_t)
        s = self.Wh_g(Ag)
        a_t, a_g = self.gate_t(Ax, s), self.gate_g(Ag, s)
        he = self._h(h)
        z_t, _ = self.prox_t(Ax - self.K(self.W_t, a_t, s, he), sigma, None)
        z_g, _ = self.prox_g(Ag - self.K(self.W_g, a_g, s), sigma, None)
        z_s, cache = self.prox_s(s, [s], sigma, cache)              # v = Wh_g A_g g = s here
        return (x, g, s, z_t, z_g, z_s), cache

    def forward(self, state, y_t, E_t=None, sigma=None, y_g=None, E_g=None, h=None, cache=None):
        x, g, s, z_t, z_g, z_s = state
        he = self._h(h)
        Ag = self.A_g(g)                             # guided: g = w, so this is A_g w throughout
        a_t = self.gate_t(self.A_t(x), s)            # the 1x1 attention, fixed for this sweep
        a_g = self.gate_g(Ag, s)
        tau_x, th = self.tau_x(sigma, ref=x), self.theta(sigma, ref=x)
        x_new = x - tau_x * (gram(E_t, x) - y_t + self.B_t(z_t))
        if self.joint:
            if y_g is None:
                raise ValueError("a joint GuideSplitLayer needs the guide's y~_g (and E_g)")
            g_new = g - self.tau_g(sigma, ref=g) * (gram(E_g, g) - y_g + self.B_g(z_g))
        else:
            g_new = g
        s_new = s - self.tau_s(sigma, ref=s) * (z_s - self.Kh(self.Wh_t, a_t, z_t, he)
                                                - self.Kh(self.Wh_g, a_g, z_g))
        x_bar = x_new + th * (x_new - x)
        s_bar = s_new + th * (s_new - s)
        if self.joint:
            Ag_bar = self.A_g(g_new + th * (g_new - g))
            v = [self.Wh_g(Ag_bar)]
        else:
            Ag_bar, v = Ag, [self.Wh_g(Ag)]
        z_t, _ = self.prox_t(z_t + self.A_t(x_bar) - self.K(self.W_t, a_t, s_bar, he), sigma, None)
        z_g, _ = self.prox_g(z_g + Ag_bar - self.K(self.W_g, a_g, s_bar), sigma, None)
        z_s, cache = self.prox_s(z_s + s_bar, v, sigma, cache)
        return (x_new, g_new, s_new, z_t, z_g, z_s), cache


def tie_latent_prox_(layers):
    """R(s)'s W_theta, W_phi, W_alpha, W_beta, gamma shared by every layer (as LGGS's)."""
    src = layers[0].prox_s.prox
    if not getattr(src, "grouped", True):
        return layers
    for layer in layers[1:]:
        dst = layer.prox_s.prox
        dst.Wtheta, dst.Wphi, dst.Walpha, dst.Wbeta = src.Wtheta, src.Wphi, src.Walpha, src.Wbeta
        dst.gamma = src.gamma
        if getattr(src, "separate_guide_w", False):
            dst.Wphi_g, dst.Walpha_g = src.Wphi_g, src.Walpha_g
    return layers


class GuideSplitNet(nn.Module):
    """K untied GuideSplitLayer sweeps. forward(y, guide, E, sigma) -> (x_hat, state), as
    NCSRLPDSNet; joint recon instead passes the guide's measurement (y_g, E_g) and gets the guide's
    reconstruction back too: (x_hat, state, g_hat).

    acs_cal: None, or {"acs_lines": int | None, "center_frac": float | None, "sigma": px,
    "eps": float} -- the per-scan PD -> PDFS gain h_t on the target's K (module docstring)."""

    guided = True
    guide_domain = "image"

    def __init__(self, K=30, M=169, Ms=None, P=7, s=2, joint=False, lam_t0=1e-3, lam_g0=1e-2,
                 lam_s0=1e-3, tau0=0.5, tau_s0=0.5, theta0=0.0, degrees=0, prox_degrees=None,
                 k_Mh=32, k_heads=1, Mh=64, window=1, guide_window=15, joint_softmax=True,
                 sim_fun="pidistance", dK=5, nheads=1, rho0=1.0, init_strategy="semi_orthogonal",
                 attn_backend="gather", triton_materialize=False, qk_init="torch",
                 preproc="kspace", spectral_init=True, acs_cal=None, checkpoint_layers=False):
        super().__init__()
        self.checkpoint_layers = bool(checkpoint_layers)
        if preproc not in ("kspace", "image"):
            raise ValueError(f"preproc must be 'kspace' or 'image', got {preproc!r}")
        self.K, self.joint, self.preproc, self.pad_stride = int(K), bool(joint), preproc, int(s)
        self.acs_cal = None if acs_cal is None else dict(acs_cal)
        prox_kws = dict(Mh=Mh, window=window, guide_window=guide_window,
                        joint_softmax=joint_softmax, sim_fun=sim_fun, dK=dK, nheads=nheads,
                        rho0=rho0, init_strategy=init_strategy, attn_backend=attn_backend,
                        triton_materialize=triton_materialize, qk_init=qk_init)
        proto = GuideSplitLayer(M, Ms, P=P, stride=s, joint=joint, lam_t0=lam_t0, lam_g0=lam_g0,
                                lam_s0=lam_s0, tau0=tau0, tau_s0=tau_s0, theta0=theta0,
                                degrees=degrees, prox_degrees=prox_degrees, k_Mh=k_Mh,
                                k_heads=k_heads, prox_kws=prox_kws)
        proto.init_filters()
        if spectral_init:
            proto.spectral_normalize()
        self.layers = nn.ModuleList([proto] + [copy.deepcopy(proto) for _ in range(self.K - 1)])
        tie_latent_prox_(self.layers)

    # -- inputs -------------------------------------------------------------------------------
    def _pre(self, y, E):
        if E is None:
            E = Identity()
        if self.preproc == "kspace":
            y_tilde, E, params = kspace_pre_process(y, E, self.pad_stride)
            return y_tilde, E, params, kspace_post_process
        x_adj = y if isinstance(E, Identity) else E.adjoint(y)
        y_tilde, params = pre_process(x_adj, self.pad_stride)
        return y_tilde, E, params, (lambda x, p: post_process(x, list(p)))

    def _onto(self, w, ref):
        pad = calc_pad_2d(*w.shape[-2:], self.pad_stride)
        if any(pad):
            w = _pad_complex(w, pad)
        if w.shape[-2:] != ref.shape[-2:]:
            raise ValueError(f"guide grid {tuple(w.shape[-2:])} != measurement grid "
                             f"{tuple(ref.shape[-2:])}")
        return w

    def _prep_guide(self, guide, ref):
        """One guide, mean-subtracted and padded onto y~'s grid (as NCSRLPDSNet)."""
        gs = as_guide_list(guide)
        if len(gs) != 1:
            raise ValueError(f"GuideSplitNet takes one guide, got {len(gs)}")
        w = gs[0].to(ref.dtype)
        return self._onto(w - w.mean(dim=(-3, -2, -1), keepdim=True), ref)

    @torch.no_grad()
    def _acs_gain(self, y, E, guide):
        """h_t on E's image grid: local_gain(w_acs, x_acs) from this measurement's ACS band."""
        from models.contrast_transfer import acs_images, local_gain
        from physics.mask import resolve_acs_lines
        w = as_guide_list(guide)[0]
        lines = resolve_acs_lines(y.shape[-1], self.acs_cal.get("acs_lines"),
                                  self.acs_cal.get("center_frac"))
        xa, wa = acs_images(y, E, w, lines)
        return local_gain(wa, xa, float(self.acs_cal.get("sigma", 8.0)),
                          float(self.acs_cal.get("eps", 0.01)))

    def _to_code_grid(self, h, ref):
        """h on y~'s grid (padded with 1: no gain change outside), averaged onto the code grid."""
        pad = calc_pad_2d(*h.shape[-2:], self.pad_stride)
        if any(pad):
            h = _pad_complex(h - 1, pad, mode="constant") + 1
        if h.shape[-2:] != ref.shape[-2:]:
            raise ValueError(f"gain grid {tuple(h.shape[-2:])} != {tuple(ref.shape[-2:])}")
        st = self.pad_stride
        return torch.complex(F.avg_pool2d(h.real, st), F.avg_pool2d(h.imag, st)) if st > 1 else h

    # -- forward ------------------------------------------------------------------------------
    def forward(self, y, guide=None, E=None, sigma=None, y_g=None, E_g=None, state=None):
        if E is None:
            E = Identity()
        h_img = None
        if self.acs_cal is not None:
            if self.joint:
                raise NotImplementedError("acs_cal with joint recon: the guide is not given")
            h_img = self._acs_gain(y, E, guide)           # before preprocessing replaces E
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
        h = None if h_img is None else self._to_code_grid(h_img.to(y_t.dtype), y_t)
        cache = {}
        if state is None:
            state, cache = self.layers[0].cold_start(y_t, g0, sigma, h, cache)
        ck = self.checkpoint_layers and torch.is_grad_enabled()
        for layer in self.layers:
            if ck:
                state, cache = self._checkpointed(layer, state, y_t, E_t, sigma, yg_t, E_g, h,
                                                  cache)
            else:
                state, cache = layer(state, y_t, E_t, sigma, y_g=yg_t, E_g=E_g, h=h, cache=cache)
        x_hat = post(state[0], params)
        if self.joint:
            return x_hat, state, post_g(state[1], params_g)
        return x_hat, state

    @staticmethod
    def _checkpointed(layer, state, y_t, E_t, sigma, y_g, E_g, h, cache):
        """One layer under a non-reentrant checkpoint (recomputed in the backward). The latent
        prox's cache (adjacencies and refresh counter) goes in as a COPY: the recompute starts
        from the same cache as the forward did, so it builds or reuses the same adjacency."""
        def f(*st):
            return layer(st, y_t, E_t, sigma, y_g=y_g, E_g=E_g, h=h, cache=dict(cache))
        return checkpoint(f, *state, use_reentrant=False)

    @torch.no_grad()
    def project(self):
        with batched_projection():
            for layer in self.layers:
                layer.project_()

    def extra_repr(self):
        n = sum(p.numel() for p in self.parameters())
        L = self.layers[0]
        return (f"K={self.K}, M={L.M}, Ms={L.Ms}, joint={self.joint}, "
                f"acs_cal={self.acs_cal is not None}, checkpoint_layers={self.checkpoint_layers}, "
                f"params={n}")
