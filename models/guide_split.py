"""
GuideSplit -- unrolled primal-dual reconstruction with a SHARED LATENT and sparse contrast-specific
residuals (2026-12-03; the objective, its derivation and the design decisions are in
notes/guide_split_objective.md).

    min_{x, g, s}  1/2 ||E_t x - y_t||^2 (+ mu/2 ||E_g g - y_g||^2, joint recon)
                   + lam_t ||A_t x - K_t s||_1      the target's codes off the shared latent
                   + lam_g ||A_g g - K_g s||_1      the guide's codes off it: guide-only (fat)
                   + R(s)                           a GUIDED GROUP THRESHOLD on the latent
                  (+ lam_x ||A_t x||_1              code_l1: LPDSNet's prior on x's own codes)

residual="l2" (2026-12-08) squares the two residual terms, mu_c/2 ||A_c c - K_c s||^2, which with
code_l1 (2026-12-10) gives the fusion of the three priors: LPDSNet's analysis sparsity on x,
MC-VarNet's squared coupling to a common part, LGGS's guided group threshold on that common part.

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

GATE REFRESH (`gate_dK`, 2026-12-03): the gates rebuilt every gate_dK layers and reused in between,
one set of gate weights for the net -- LGGS's schedule for its adjacency (dK) and its tied W's.

LOW-RANK LATENT (Ms < M, 2026-12-03): LGGS does its nonlocal work in an Mh-dim projection of the
code (W_theta, W_phi, W_alpha: M -> Mh; W_beta^T back to M) while the code and its dual stay M;
NCSR-LPDS's value bottleneck (W_v, W_o) does the same for its attention. Here the latent itself
lives there: Wh_c compresses M -> Ms (W_alpha's role), W_c expands Ms -> M (W_beta^T's), so s,
its dual, its update and R(s) all cost Ms channels, and the four 1x1 maps M Ms instead of M^2.
Only what fits in Ms directions can be shared; the rest of each contrast is its sparse residual.
k_Mh None keys the gate on s itself (the latent is already small); only the query is projected.

R(s): LGGS's GUIDED GROUP THRESHOLD (models/guided_prox.py), on the latent's dual: s's group
energies pooled over a self window (1x1, as LGGS) and a guide window (`guide_window`: 3x3 at the
DualCDL settings every current cell uses, 15x15 in the first cells) whose keys come from
the guide projected into the latent, v = Wh_g A_g w. Its W's are shared by every layer (as LGGS).
SYMMETRIC KEYS (`sym_keys`, joint recon, 2026-12-05): both images are degraded there, so neither
should key R(s) alone -- a second guide-window branch keyed on the target, Wh_t A_t x, joins the guide's
under the one joint softmax, and s starts at a LEARNED per-channel combination of the two
projections (s0_mix, 1/2 and 1/2 at init: how far each image is trusted at the start).
GUIDE LOGITS (`guide_logit0`, 2026-12-05): s0_mix sets that trust once; these carry it through the
unroll. Each layer's R(s) adds a learned logit per guide branch and head to every score of the
branch inside the joint softmax (a constant on a branch's log-sum-exp in the fused merge: no
kernel change). Negative, the self entry dominates and R(s) acts as a per-pixel threshold, the
LPDS end; it starts at guide_logit0 on layer 0 and rises linearly to 0 by guide_logit_layers
(K // 3), JointLGGS's plain-threshold warm-up (K0) made soft and learned. With sym_keys the two
branches' logits are separate, so each layer can also weigh the target's keys against the guide's.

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
    z_x+ = clip(z_x + A_t x_bar)                              code_l1 only (and z_gx, joint)

with residual="l2" the two residual duals are a linear shrink mu/(1+mu) (.) in place of the clip,
and with code_l1 the x-step reads B_t(z_t + z_x).

Cold start from the NCSR end: s = Wh_g A_g g (= A_g g at init), each dual the prox of its argument.

Scope: one guide. Guided recon runs it as any guided net: forward(y, guide, E, sigma) ->
(x_hat, state). Joint recon (training/joint_recon.py) hands it the side k-space as `guide` (the
guide's operator built as JointLGGS's) and gets (x_hat, {"guide_recon": g_hat, "state": state}).
"""

from __future__ import annotations

import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from models import compile_glue
from models.base import batched_projection, project_conv, set_weight
from models.components import Conv2d, ConvTranspose2d, to_complex, to_planar
from models.guided_prox import as_guide_list, build_guided_prox
from models.guided_lpds import _primal_step
from models.lpds import _per_channel, gram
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


class QuadraticDual(nn.Module):
    """The dual step for an L2 RESIDUAL, (mu/2) ||r||^2 in place of lam ||r||_1 (`residual="l2"`,
    2026-12-08): the prox of its conjugate (1/(2 mu)) ||z||^2 at dual step 1,

        z <- mu / (1 + mu) (z + A x - K s)          fixed point z = mu r, the residual's gradient

    a per-channel linear shrink in place of the clip. mu >= 0 per channel and layer, a Polynomial in
    sigma like the clip's threshold. Complex and planar codes (planar: [re; im], channel m pairs
    with m + M)."""

    def __init__(self, channels, mu0=1.0, degrees=0):
        super().__init__()
        self.channels = int(channels)
        self.mu = Polynomial(channels, degrees=degrees, tau0=mu0)

    def forward(self, z, sigma=None, cache=None):
        mu = self.mu(sigma, ref=z).clamp_min(0.0)
        c = mu / (1.0 + mu)
        if not z.is_complex() and z.shape[1] == 2 * self.channels:
            c = torch.cat([c, c], dim=1)
        return z * c, cache

    @torch.no_grad()
    def project_(self):
        self.mu.project_(lo=0.0)


def _heads(a, z):
    """a (B, nheads, h, w) over z's channels in nheads equal groups."""
    nh = a.shape[1]
    if nh == 1:
        return a * z
    B, M, h, w = z.shape
    return (a.unsqueeze(2) * z.view(B, nh, M // nh, h, w)).view(B, M, h, w)


# -- PLANAR STATE (2026-12-03) ----------------------------------------------------------------------
# Under `training.planar_state` the iterates are real [re; im] tensors (LGGS's layout: channel m
# pairs with m + C). The convs and both proxes take that form as it is (planar convs, the fused
# triton clip of SoftThreshold, the guided prox's planar compiled path); the elementwise glue
# between them is below, pure functions that `compile_glue` (training.guided_compile) fuses into
# one kernel each, forward and backward. Same maps as the complex path, to fp roundoff.
def _glue_gate(q, k, rho, bias, nheads):
    """The 1x1 attention's weight from planar q, k (B, 2 nh d, h, w): sigmoid(rho sim + bias),
    sim = (|k^H q| - |k|^2 / 2) / sqrt(d) per head."""
    B, C2, H, W = q.shape
    d = C2 // 2 // nheads
    q5 = q.reshape(B, 2, nheads, d, H, W)
    k5 = k.reshape(B, 2, nheads, d, H, W)
    qr, qi, kr, ki = q5[:, 0], q5[:, 1], k5[:, 0], k5[:, 1]
    re = (kr * qr + ki * qi).sum(2)
    im = (kr * qi - ki * qr).sum(2)
    kk = (k5 * k5).sum(dim=(1, 3))
    sim = (torch.sqrt(re * re + im * im + 1e-20) - 0.5 * kk) / math.sqrt(d)
    return torch.sigmoid(rho.view(1, -1, 1, 1) * sim + bias.view(1, -1, 1, 1))


def _glue_heads(a, z):
    """a (B, nh, h, w) over a planar z's channels in nh groups (both halves alike)."""
    B, C2, H, W = z.shape
    nh = a.shape[1]
    return (z.reshape(B, 2, nh, C2 // 2 // nh, H, W)
            * a.reshape(B, 1, nh, 1, H, W)).reshape(z.shape)


def _glue_dual_pre_nogate(z, Ax, Ws):
    """z + A x - W s: the residual dual's prox argument without a gate (GuideSplitLayer(gate=False))."""
    return z + Ax - Ws


def _glue_dual_pre(z, Ax, Ws, a):
    """z + A x - a (.) W s: the residual dual's prox argument."""
    return z + Ax - _glue_heads(a, Ws)


def _glue_neg_scale(a, s):
    """-a (.) s, a (B, 1, h, w) one gate head over every channel of a planar s."""
    return -(a * s)


class AdjointConv1x1(nn.Module):
    """W^H for a complex 1x1 Conv2d W, with no parameters of its own (GuideSplitLayer(tie_adjoint=
    True), 2026-12-11): K is a matrix multiply per pixel, so its adjoint is the conjugate transpose,
    not a second learned map. Reads W's weights at every call, so it follows W through training,
    `.to()` and load_state_dict. Complex or planar ([re; im], channel m pairs with m + M) codes in,
    the same form out: the planar map is the transpose of W's real block weight

        [ wr  -wi ]^T   [ wr^T   wi^T ]
        [ wi   wr ]   = [ -wi^T  wr^T ]   (rows: the 2 Ms outputs; columns: the 2 M inputs)."""

    def __init__(self, W):
        super().__init__()
        self._fwd = [W]          # a list: W is the layer's own submodule, not registered twice

    @property
    def fwd(self):
        return self._fwd[0]

    @property
    def weight(self):
        """(Ms, M, 1, 1) complex: W^H, for readers of a Conv2d's .weight."""
        return self.fwd.weight.transpose(0, 1).conj()

    def _block(self):
        wr = self.fwd.conv_real.weight[:, :, 0, 0]          # (M, Ms)
        wi = self.fwd.conv_imag.weight[:, :, 0, 0]
        top = torch.cat((wr.t(), wi.t()), dim=1)
        bot = torch.cat((-wi.t(), wr.t()), dim=1)
        return torch.cat((top, bot), dim=0)[:, :, None, None]   # (2 Ms, 2 M, 1, 1)

    def forward(self, z):
        if z.is_complex():
            out = F.conv2d(torch.cat((z.real, z.imag), dim=1), self._block())
            n = out.shape[1] // 2
            return torch.complex(out[:, :n], out[:, n:])
        return F.conv2d(z, self._block())

    def extra_repr(self):
        return "adjoint of a 1x1 complex conv (no parameters)"


def _w(W, x):
    """W x, or x itself when the map is absent (GuideSplitLayer(direct=True): no K)."""
    return x if W is None else W(x)


def _glue_add3(z, Ax, Wn):
    """z + A x + Wn in one pass; its backward hands the one gradient to all three."""
    return z + Ax + Wn


def _glue_latent_step(s, z_s, kt, kg, tau, theta):
    s_new = s - tau * (z_s - kt - kg)
    return s_new, s_new + theta * (s_new - s)


def _glue_cmul(h, s, conj):
    """h (.) s, or conj(h) (.) s, with h planar (B, 2, h, w) and s planar (B, 2C, h, w)."""
    B, C2, H, W = s.shape
    s5 = s.reshape(B, 2, C2 // 2, H, W)
    sr, si = s5[:, 0], s5[:, 1]
    hr, hi = h[:, :1], h[:, 1:]
    if conj:
        hi = -hi
    return torch.stack((hr * sr - hi * si, hr * si + hi * sr), dim=1).reshape(s.shape)


def _glue_gain(h, beta):
    """h_eff = 1 + beta (h - 1) on a planar gain (B, 2, h, w)."""
    one = torch.zeros_like(h)
    one[:, :1] = 1.0
    return one + beta * (h - one)


class GuideSplitLayer(nn.Module):
    """One primal-dual sweep of the guide-split objective (module docstring).

    state = (x, g, s, z_t, z_g, z_s): x, g images (B, 1, H, W); s (B, Ms, h, w) the shared latent
    on the code grid; z_t, z_g (B, M, h, w), z_s (B, Ms, h, w) the duals. `joint`: g is a primal
    variable with its own data term; otherwise g is the given guide and never changes.
    `prox_kws`: the guided group threshold's (LGGS's: Mh, window, guide_window, sim_fun, dK, ...).
    """

    # SPEED (2026-12-04; scripts/bench_vs_dualcdl.py gslayer). Both are exact identities -- the
    # maps change by fp roundoff only -- and class-level kill switches for an A/B.
    #   COMMUTE_GATE  with one gate head, K^H z = Wh(a z) is formed as a Wh(z): the per-pixel
    #                 gate on Ms channels instead of M (`Kh`)
    #   FUSED_DUAL    planar + compiled glue: K s = W(a h s), the gate on Ms channels, and the
    #                 dual's argument z + A x + W(-a h s) one 3-way sum (`_dual_update`); the clip
    #                 stays the hand-written triton one. (Clip and sum in ONE compiled function
    #                 was tried and lost: inductor stored the sum and re-read the M-channel
    #                 tensors three times in the backward, 2.3 -> 2.8 ms a dual on an L40S.)
    COMMUTE_GATE = True
    FUSED_DUAL = True

    # trim_dead (GuideSplitNet.trim_dead_layers_): 0 a full sweep; 1 the second-to-last (no z_s,
    # no guided keys, z_g only if joint); 2 the last (the primal step(s) alone, _primal_only).
    # A class default, so untrimmed nets and their checkpoints are untouched.
    tail = 0

    def __init__(self, M=64, Ms=None, P=7, stride=2, joint=False, lam_t0=1e-3, lam_g0=1e-2,
                 lam_s0=1e-3, tau0=0.5, tau_s0=0.5, theta0=0.0, degrees=0, prox_degrees=None,
                 k_Mh=32, k_heads=1, prox_kws=None, gate_dK=None, zero_mean_analysis=False,
                 direct=False, sym_keys=False, residual="l1", mu_t0=0.1, mu_g0=1.0,
                 code_l1=False, lam_x0=1e-3, gate=True, tie_adjoint=False):
        super().__init__()
        # gate (2026-12-10): False drops the 1x1 attention, K_c s = W_c (h_c (.) s) -- the gates
        # of the trained g1 nets came out nearly flat. No Gate1x1 parameters then.
        self.use_gate = bool(gate)
        # tie_adjoint (2026-12-11, the user): K^H is the conjugate transpose of K, not a second
        # learned map -- K is only a matrix multiply. Halves the latent maps; K stays per layer.
        self.tie_adjoint = bool(tie_adjoint)
        # code_l1 (2026-12-10): LPDSNet's analysis sparsity on each primal image's OWN codes,
        # lam_x ||A_t x||_1 (and lam_x ||A_g g||_1, joint), through the same A_t the coupling
        # term uses -- the codes themselves sparse, then pulled toward K_t s. One more M-channel
        # dual z_x per image, clipped; the x-step reads B_t(z_t + z_x), so no extra conv. At
        # mu_t -> 0 the target's half is LPDSNet's layer exactly. State: (..., z_s, z_x[, z_gx]).
        self.code_l1 = bool(code_l1)
        # residual (2026-12-08): "l1" the two residual terms lam ||A x - K s||_1 (their duals
        # clipped); "l2" (mu/2) ||A x - K s||^2 (their duals a linear shrink, QuadraticDual), mu
        # starting at mu_t0 / mu_g0 -- the guide's ten times the target's, as lam_g0 / lam_t0
        if residual not in ("l1", "l2"):
            raise ValueError(f"residual must be 'l1' or 'l2', got {residual!r}")
        self.residual = residual
        # sym_keys (2026-12-05; joint recon): R(s) keyed on BOTH images -- two guide branches,
        # Wh_t A_t x_bar and Wh_g A_g g_bar, under the one joint softmax -- and the cold start a
        # learned per-channel combination of Wh_t A_t x0 and Wh_g A_g g0 (GuideSplitNet.s0_mix,
        # 1/2 and 1/2 at init). Off: the guide alone keys R(s) and seeds s (the guided design,
        # where g is the fully-sampled guide)
        self.sym_keys = bool(sym_keys)
        # direct (2026-12-04): no 1x1 maps -- A_t and A_g analyse straight into the shared
        # latent (M = Ms), K s = a (.) s: one code for both contrasts, two dictionaries (coupled
        # dictionary learning), the gate the only per-pixel departure from the guide
        self.direct = bool(direct)
        if self.direct and Ms is not None and int(Ms) != int(M):
            raise ValueError(f"direct GuideSplit has no K: the latent IS the code, Ms = M; got "
                             f"M = {M}, Ms = {Ms}")
        # zero_mean_analysis (the DualCDL repo's a_moments 0, as LGGSNet's): A_t and A_g zero-mean
        # over their taps, at init (GuideSplitNet, after the spectral scaling) and in project_();
        # the synthesis free
        self.zero_mean_analysis = bool(zero_mean_analysis)
        # gate_dK: the gates are rebuilt every gate_dK layers and reused in between (as LGGS's
        # adjacency every dK); None: every layer
        self.gate_dK = None if gate_dK is None else int(gate_dK)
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
        # K = gate x W (latent -> each contrast's codes); Kh = Wh x gate (the adjoints: learned,
        # or with tie_adjoint W^H exactly).
        # Ms < M: W expands the low-rank latent as LGGS's W_beta^T does, Wh compresses as W_alpha
        if self.direct:
            self.W_t = self.W_g = self.Wh_t = self.Wh_g = None
        else:
            self.W_t, self.W_g = (Conv2d(Ms, M, 1, bias=False, complex=True) for _ in range(2))
            if self.tie_adjoint:
                self.Wh_t, self.Wh_g = AdjointConv1x1(self.W_t), AdjointConv1x1(self.W_g)
            else:
                self.Wh_t, self.Wh_g = (Conv2d(M, Ms, 1, bias=False, complex=True)
                                        for _ in range(2))
        if self.use_gate:
            self.gate_t = Gate1x1(M, Ms, Mh=k_Mh, nheads=k_heads)
            self.gate_g = Gate1x1(M, Ms, Mh=k_Mh, nheads=k_heads)
        else:
            self.gate_t = self.gate_g = None
        self.cal_beta = nn.Parameter(torch.ones(()))   # h_eff = 1 + beta (h - 1), with acs_cal
        # dual proxes: clipping for the two residuals, the guided group threshold for R(s)
        if self.residual == "l2":
            self.prox_t = QuadraticDual(M, mu0=mu_t0, degrees=pdeg)
            self.prox_g = QuadraticDual(M, mu0=mu_g0, degrees=pdeg)
        else:
            self.prox_t = build_prox(M, dual=True, tau0=lam_t0, degrees=pdeg)
            self.prox_g = build_prox(M, dual=True, tau0=lam_g0, degrees=pdeg)
        if self.code_l1:
            self.prox_x = build_prox(M, dual=True, tau0=lam_x0, degrees=pdeg)
            self.prox_gx = (build_prox(M, dual=True, tau0=lam_x0, degrees=pdeg)
                            if self.joint else None)
        else:
            self.prox_x = self.prox_gx = None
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
        codes projected onto Ms directions; what lies outside starts in the guide residual.
        Ms > M (a small code under a wide latent, 2026-12-12): W_t = W_g = Q with Q^H the
        semi-orthogonal one, so K K^H = I and K s0 = A_g w, the whole guide shared as at Ms = M;
        Q is dense, so every latent channel gets a gradient from the start. A direct-key
        gate's query starts as Q^H too (the query and the key in the same frame)."""
        if weight is None:
            weight = torch.randn(self.M, 1, self.P, self.P, dtype=torch.complex64)
        for A in (self.A_t, self.A_g):
            set_weight(A, weight)
        for B in (self.B_t, self.B_g):
            if B is not None:
                set_weight(B, weight.conj())
        if self.Ms == self.M:
            Q = torch.eye(self.M, dtype=torch.complex64)
        elif self.Ms > self.M:
            Q, _ = torch.linalg.qr(torch.randn(self.Ms, self.M, dtype=torch.complex64))
            Q = Q.T.conj()
        else:
            Q, _ = torch.linalg.qr(torch.randn(self.M, self.Ms, dtype=torch.complex64))
        for W in (self.W_t, self.W_g):
            if W is not None:
                set_weight(W, Q[:, :, None, None])
        for Wh in (self.Wh_t, self.Wh_g):
            if Wh is not None and not isinstance(Wh, AdjointConv1x1):   # tied: W^H already
                set_weight(Wh, Q.T.conj()[:, :, None, None])
        for gate in (self.gate_t, self.gate_g):
            if gate is not None and gate.direct:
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
    def zero_mean_analysis_(self):
        """Project A_t and A_g onto zero-mean filters, with zero_mean_analysis; else nothing."""
        if self.zero_mean_analysis:
            for A in (self.A_t, self.A_g):
                W = A.weight
                set_weight(A, W - W.mean(dim=(-2, -1), keepdim=True))
        return self

    @torch.no_grad()
    def project_(self):
        self.zero_mean_analysis_()                   # before the unit ball (scaling keeps it)
        for m in (self.A_t, self.B_t, self.A_g, self.B_g):
            if m is not None:
                project_conv(m)
        for t in (self.tau_x, self.tau_g, self.tau_s):
            if t is not None:
                t.project_(lo=0.0)
        self.theta.project_(lo=0.0, hi=1.0)
        if self.residual == "l2":                    # mu >= 0 (the L1 cells' lam stay as they were)
            self.prox_t.project_()
            self.prox_g.project_()
        if hasattr(self.prox_s, "project_"):
            self.prox_s.project_()

    # -- the K maps ---------------------------------------------------------------------------
    def _h(self, h):
        if h is None:
            return None
        if not h.is_complex():                                     # planar (B, 2, h, w)
            return compile_glue.compiled(_glue_gain)(h, self.cal_beta)
        return 1 + self.cal_beta * (h - 1)

    @staticmethod
    def _hs(h, s, conj=False):
        if h is None:
            return s
        if not s.is_complex():
            return compile_glue.compiled(_glue_cmul)(h, s, conj)
        return (h.conj() if conj else h) * s

    def K(self, W, a, s, h=None):
        Ws = _w(W, self._hs(h, s))
        if a is None:                                # gate=False
            return Ws
        return _heads(a, Ws) if Ws.is_complex() else compile_glue.compiled(_glue_heads)(a, Ws)

    def Kh(self, Wh, a, z, h=None):
        if a is None:                                # gate=False
            return self._hs(h, _w(Wh, z), conj=True)
        if a.shape[1] == 1 and self.COMMUTE_GATE:
            # one gate head: a is a per-pixel scalar over all of z's channels and Wh is 1x1
            # (linear per pixel), so Wh(a z) = a Wh(z) -- the product on Ms channels, not M
            # (the M-channel a z, its write, its read and its backward pass are gone)
            Wz = _w(Wh, z)
            za = _heads(a, Wz) if Wz.is_complex() else compile_glue.compiled(_glue_heads)(a, Wz)
            return self._hs(h, za, conj=True)
        za = _heads(a, z) if z.is_complex() else compile_glue.compiled(_glue_heads)(a, z)
        return self._hs(h, _w(Wh, za), conj=True)

    @staticmethod
    def _gate(gate, code, s):
        if s.is_complex():
            return gate(code, s)
        k = s if gate.direct else gate.Wk(s)
        return compile_glue.compiled(_glue_gate)(gate.Wq(code), k, gate.rho, gate.bias,
                                                 gate.nheads)

    def _gates(self, x, Ag, s, cache):
        if not self.use_gate:
            return None, None
        """(a_t, a_g) for this sweep ((None, None) with gate=False): built from the incoming x, A_g g and s; with gate_dK only on
        every gate_dK-th layer (counted from the cold start), the cached pair otherwise. The
        counter and the gates live in the latent prox's cache, which checkpointing copies."""
        if self.gate_dK is not None and cache is not None:
            n = cache.get("gate_n", 0)
            if "gate" in cache and n % self.gate_dK != 0:
                cache["gate_n"] = n + 1
                return cache["gate"]
        a = (self._gate(self.gate_t, self.A_t(x), s), self._gate(self.gate_g, Ag, s))
        if self.gate_dK is not None and cache is not None:
            cache["gate"], cache["gate_n"] = a, cache.get("gate_n", 0) + 1
        return a

    def _dual_arg(self, z, Ax, W, a, s, h=None):
        """z + A x - K s, the residual dual's prox argument."""
        if z.is_complex():
            return z + Ax - self.K(W, a, s, h)
        if a is None:
            return compile_glue.compiled(_glue_dual_pre_nogate)(z, Ax, _w(W, self._hs(h, s)))
        return compile_glue.compiled(_glue_dual_pre)(z, Ax, _w(W, self._hs(h, s)), a)

    def _dual_update(self, prox, z, Ax, W, a, s, sigma, h=None):
        """prox(z + A x - K s), the residual dual's step. Planar, compiled glue and one gate head
        (FUSED_DUAL): K s = a W(h s) = W(a h s) (a a per-pixel scalar, W 1x1), so the gate rides
        on the Ms-channel side -- its backward reduces over Ms channels, not M, and no M-channel
        a (.) grad is formed -- and the argument is one 3-way sum whose single gradient serves z,
        A x and W s alike. Otherwise `_dual_arg`, as before. The prox is the same either way."""
        if (self.FUSED_DUAL and not z.is_complex() and compile_glue.enabled()
                and a is not None and a.shape[1] == 1):
            Wn = _w(W, self._hs(h, compile_glue.compiled(_glue_neg_scale)(a, s)))
            arg = compile_glue.compiled(_glue_add3)(z, Ax, Wn)
        else:
            arg = self._dual_arg(z, Ax, W, a, s, h)
        return prox(arg, sigma, None)[0]

    def guide_latent(self, g):
        """The guide in the latent, for R(s)'s guide window: v = Wh_g A_g g."""
        return [_w(self.Wh_g, self.A_g(g))]

    # -- forward ------------------------------------------------------------------------------
    def cold_start(self, y_t, g, sigma=None, h=None, cache=None, Ag=None, mix=None):
        """`mix` (sym_keys): (2, Ms) real weights, s0 = mix[0] Wh_t A_t x0 + mix[1] Wh_g A_g g0
        per latent channel (GuideSplitNet.s0_mix, learned); None = (1/2, 1/2)."""
        x, Ax = y_t, self.A_t(y_t)
        Ag = self.A_g(g) if Ag is None else Ag
        s = _w(self.Wh_g, Ag)
        keys = [s]                                                   # v = Wh_g A_g g = s here
        if self.sym_keys:
            st = _w(self.Wh_t, Ax)
            keys = [st, s]
            if mix is None:
                s = 0.5 * (st + s)
            else:
                at, ag = (_per_channel(m.view(1, -1, 1, 1), s) for m in mix)
                s = at * st + ag * s
        if self.use_gate:
            a_t, a_g = self._gate(self.gate_t, Ax, s), self._gate(self.gate_g, Ag, s)
        else:
            a_t = a_g = None
        if self.use_gate and self.gate_dK is not None and cache is not None:
            cache["gate"], cache["gate_n"] = (a_t, a_g), 1
        he = self._h(h)
        z_t = self._dual_update(self.prox_t, torch.zeros_like(Ax), Ax, self.W_t, a_t, s, sigma,
                                he)
        z_g = self._dual_update(self.prox_g, torch.zeros_like(Ag), Ag, self.W_g, a_g, s, sigma)
        z_s, cache = self.prox_s(s, keys, sigma, cache)
        return (x, g, s, z_t, z_g, z_s) + self._code_duals(None, Ax, Ag, sigma), cache

    def _code_duals(self, zs, Ax, Ag, sigma):
        """code_l1's duals as a tuple to append to the state: (clip(z_x + A_t x_bar),) and, joint,
        clip(z_gx + A_g g_bar) after it; () without code_l1. zs: the incoming (z_x[, z_gx]),
        None at the cold start (z = 0, so the clip of the code itself)."""
        if not self.code_l1:
            return ()
        pairs = [(self.prox_x, Ax)] + ([(self.prox_gx, Ag)] if self.joint else [])
        return tuple(prox(code if zs is None else zs[i] + code, sigma, None)[0]
                     for i, (prox, code) in enumerate(pairs))

    def _primal_only(self, state, y_t, E_t, sigma, y_g, E_g, planar):
        """The net's LAST sweep under trim_dead: the primal step(s) alone, x (and, joint, g) from
        the incoming duals. The latent step, the gates and every dual update after it feed nothing
        the output reads, so they are not taken; s and the duals pass through."""
        x, g, s, z_t, z_g, z_s = state[:6]
        zc = state[6:]
        tau_x, th = self.tau_x(sigma, ref=x), self.theta(sigma, ref=x)
        step = compile_glue.compiled(_primal_step) if planar else _primal_step
        zt_all = z_t + zc[0] if self.code_l1 else z_t
        x_new, _ = step(x, gram(E_t, x, planar) - y_t, self.B_t(zt_all), tau_x, th)
        g_new = g
        if self.joint:
            if y_g is None:
                raise ValueError("a joint GuideSplitLayer needs the guide's y~_g (and E_g)")
            zg_all = z_g + zc[1] if self.code_l1 else z_g
            g_new, _ = step(g, gram(E_g, g, planar) - y_g, self.B_g(zg_all),
                            self.tau_g(sigma, ref=g), th)
        return (x_new, g_new, s, z_t, z_g, z_s) + zc

    def forward(self, state, y_t, E_t=None, sigma=None, y_g=None, E_g=None, h=None, cache=None,
                Ag=None):
        """`Ag`: A_g g when the net computed it once (GuideSplitNet(tie_A_g=True), guided)."""
        x, g, s, z_t, z_g, z_s = state[:6]
        zc = state[6:]                               # code_l1's (z_x[, z_gx]); () without
        planar = not x.is_complex()                  # the planar state (GuideSplitNet)
        if self.tail == 2:
            return self._primal_only(state, y_t, E_t, sigma, y_g, E_g, planar), cache
        he = self._h(h)
        if Ag is None:                               # guided: g = w, so this is A_g w throughout
            Ag = self.A_g(g)
        a_t, a_g = self._gates(x, Ag, s, cache)      # the 1x1 attention, fixed for this sweep
        tau_x, th = self.tau_x(sigma, ref=x), self.theta(sigma, ref=x)
        tau_s = self.tau_s(sigma, ref=s)
        if planar:
            tau_s = _per_channel(tau_s, s)
        step = compile_glue.compiled(_primal_step) if planar else _primal_step
        # code_l1: B_t(z_t + z_x) -- both duals live on A_t's codes, so one transposed conv
        zt_all = z_t + zc[0] if self.code_l1 else z_t
        x_new, x_bar = step(x, gram(E_t, x, planar) - y_t, self.B_t(zt_all), tau_x, th)
        if self.joint:
            if y_g is None:
                raise ValueError("a joint GuideSplitLayer needs the guide's y~_g (and E_g)")
            zg_all = z_g + zc[1] if self.code_l1 else z_g
            g_new, g_bar = step(g, gram(E_g, g, planar) - y_g, self.B_g(zg_all),
                                self.tau_g(sigma, ref=g), th)
        else:
            g_new = g
        lstep = compile_glue.compiled(_glue_latent_step) if planar else _glue_latent_step
        s_new, s_bar = lstep(s, z_s, self.Kh(self.Wh_t, a_t, z_t, he),
                             self.Kh(self.Wh_g, a_g, z_g), tau_s, th)
        Ag_bar = self.A_g(g_bar) if self.joint else Ag
        Ax_bar = self.A_t(x_bar)
        z_t = self._dual_update(self.prox_t, z_t, Ax_bar, self.W_t, a_t, s_bar, sigma, he)
        if self.tail == 1:
            # the net's second-to-last sweep (trim_dead): z_s and the guided keys feed only the
            # last sweep's latent step, which it does not take; z_g likewise, unless joint (the
            # last sweep's guide step reads it)
            if self.joint:
                z_g = self._dual_update(self.prox_g, z_g, Ag_bar, self.W_g, a_g, s_bar, sigma)
            zc = self._code_duals(zc, Ax_bar, Ag_bar, sigma)
            return (x_new, g_new, s_new, z_t, z_g, z_s) + zc, cache
        v = [_w(self.Wh_g, Ag_bar)]
        if self.sym_keys:
            v = [_w(self.Wh_t, Ax_bar)] + v                  # the target keys R(s) too
        z_g = self._dual_update(self.prox_g, z_g, Ag_bar, self.W_g, a_g, s_bar, sigma)
        z_s, cache = self.prox_s(z_s + s_bar, v, sigma, cache)
        zc = self._code_duals(zc, Ax_bar, Ag_bar, sigma)
        return (x_new, g_new, s_new, z_t, z_g, z_s) + zc, cache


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
    NCSRLPDSNet. Joint (joint=True) reconstructs the guide too and returns
    (x_hat, {"guide_recon": g_hat, "state": state}), training/joint_recon.py's contract. Its guide
    is a measurement: either (y_g, E_g) explicitly, or `guide` = the side k-space (as
    JointLGGSNet takes it: the target's coil maps, the mask read off the side's sampled columns).

    acs_cal: None, or {"acs_lines": int | None, "center_frac": float | None, "sigma": px,
    "eps": float} -- the per-scan PD -> PDFS gain h_t on the target's K (module docstring)."""

    guided = True
    guide_domain = "image"

    # The constructor defaults are the FIRST cells' settings, not the current ones (the DualCDL
    # settings, scripts/make_guided_recon_configs.py DUALCDL_LGGS, which every new cell sets
    # explicitly). Leave them: the finished runs' saved configs omit these keys, so changing a
    # default would rebuild those checkpoints as a different net at evaluation.
    def __init__(self, K=30, M=169, Ms=None, P=7, s=2, joint=False, lam_t0=1e-3, lam_g0=1e-2,
                 lam_s0=1e-3, tau0=0.5, tau_s0=0.5, theta0=0.0, degrees=0, prox_degrees=None,
                 k_Mh=32, k_heads=1, Mh=64, window=1, guide_window=15, joint_softmax=True,
                 sim_fun="pidistance", dK=5, nheads=1, rho0=1.0, init_strategy="semi_orthogonal",
                 attn_backend="gather", triton_materialize=False, qk_init="torch",
                 preproc="kspace", spectral_init=True, acs_cal=None, checkpoint_layers=False,
                 gate_dK=None, anchor=0.0, complex_proj=False, adj_blend=True,
                 zero_mean_analysis=False, direct=False, tie_A_g=False, sym_keys=False,
                 guide_logit0=None, guide_logit_layers=None, sens_net=None, guide_net=None,
                 residual="l1", mu_t0=0.1, mu_g0=1.0, code_l1=False, lam_x0=1e-3,
                 gate=True, tie_K=False, tie_adjoint=False, trim_dead=False):
        super().__init__()
        # tie_A_g (2026-12-04): one guide dictionary A_g for every layer; guided (not joint), the
        # guide is given, so A_g w is formed ONCE per forward and handed to every layer
        self.tie_A_g = bool(tie_A_g)
        self.checkpoint_layers = bool(checkpoint_layers)
        if preproc not in ("kspace", "image"):
            raise ValueError(f"preproc must be 'kspace' or 'image', got {preproc!r}")
        self.K, self.joint, self.preproc, self.pad_stride = int(K), bool(joint), preproc, int(s)
        # joint: the loader hands over the side k-space itself (training/recon.py::_guide)
        self.guide_domain = "kspace" if self.joint else "image"
        self.acs_cal = None if acs_cal is None else dict(acs_cal)
        prox_kws = dict(Mh=Mh, window=window, guide_window=guide_window,
                        joint_softmax=joint_softmax, sim_fun=sim_fun, dK=dK, nheads=nheads,
                        rho0=rho0, init_strategy=init_strategy, attn_backend=attn_backend,
                        triton_materialize=triton_materialize, qk_init=qk_init,
                        # the DualCDL repo's prior settings for R(s) (lggs_dualcdl's): the anchor
                        # on its dual clip, complex-linear W_theta / W_phi / W_alpha, and the
                        # adjacency formed afresh at every refresh
                        anchor=anchor, complex_proj=complex_proj, adj_blend=adj_blend)
        # guide_logit0 (2026-12-05): R(s)'s guide branches (the guide's; with sym_keys the
        # target's too) get a learned logit per layer and head inside the joint softmax (module
        # docstring). None: none (no parameters).
        self.guide_logit0 = None if guide_logit0 is None else float(guide_logit0)
        if self.guide_logit0 is not None:
            prox_kws.update(guide_logit_branches=2 if sym_keys else 1, guide_logit0=0.0)
        proto = GuideSplitLayer(M, Ms, P=P, stride=s, joint=joint, lam_t0=lam_t0, lam_g0=lam_g0,
                                lam_s0=lam_s0, tau0=tau0, tau_s0=tau_s0, theta0=theta0,
                                degrees=degrees, prox_degrees=prox_degrees, k_Mh=k_Mh,
                                k_heads=k_heads, prox_kws=prox_kws, gate_dK=gate_dK,
                                zero_mean_analysis=zero_mean_analysis, direct=direct,
                                sym_keys=sym_keys, residual=residual, mu_t0=mu_t0,
                                mu_g0=mu_g0, code_l1=code_l1, lam_x0=lam_x0, gate=gate,
                                tie_adjoint=tie_adjoint)
        proto.init_filters()
        if spectral_init:
            proto.spectral_normalize()
        proto.zero_mean_analysis_()                  # DualCDL's init: A zero-mean, B free
        self.layers = nn.ModuleList([proto] + [copy.deepcopy(proto) for _ in range(self.K - 1)])
        tie_latent_prox_(self.layers)
        if self.guide_logit0 is not None:
            # the warm-up schedule: guide_logit0 at layer 0, rising linearly to 0 at layer
            # guide_logit_layers (K // 3 by default) and 0 after -- the self entry dominant while
            # both images are aliased, as JointLGGS's K0 plain-threshold layers, but learned
            n = max(int(guide_logit_layers or self.K // 3), 1)
            with torch.no_grad():
                for k, layer in enumerate(self.layers):
                    layer.prox_s.prox.guide_logit.fill_(self.guide_logit0 * max(0.0, 1 - k / n))
        if self.tie_A_g:
            for layer in self.layers[1:]:
                layer.A_g = self.layers[0].A_g
        # tie_K (2026-12-10, the user: LGGS's settings): the four 1x1 latent maps W_t, W_g, Wh_t,
        # Wh_g shared by every layer, as LGGS shares its W's -- one frame between the latent and
        # the codes for the whole net; each layer keeps its steps, thresholds and mu / lam. At
        # M = 169 untied they were 4 x 169 x Ms complex per layer, 80% of an Ms 169 net.
        self.tie_K = bool(tie_K)
        if self.tie_K:
            L0 = self.layers[0]
            for layer in self.layers[1:]:
                layer.W_t, layer.W_g, layer.Wh_t, layer.Wh_g = L0.W_t, L0.W_g, L0.Wh_t, L0.Wh_g
        # sym_keys: how much the cold-start latent takes from each image, per latent channel --
        # s0 = s0_mix[0] Wh_t A_t x0 + s0_mix[1] Wh_g A_g g0, real and unconstrained (it can also
        # rescale), 1/2 and 1/2 at init. The first layer's cold start is the only user.
        self.s0_mix = (nn.Parameter(torch.full((2, proto.Ms), 0.5)) if proto.sym_keys
                       else None)
        if gate_dK is not None:
            # a gate built on one layer serves the next gate_dK - 1: one set of gate weights for
            # the net (as LGGS's tied W's), else most layers' gates would never be used
            for layer in self.layers[1:]:
                layer.gate_t, layer.gate_g = self.layers[0].gate_t, self.layers[0].gate_g
        # sens_net (2026-12-07): LEARNED COIL MAPS -- {"chans", "pools", "source", "phase_ref"}
        # of models/learned_smaps.py::LearnedSmaps, trained with the net. It replaces the coil
        # maps of E (the target's, from its undersampled k-space) and, joint, of E_g (the guide's,
        # from the side k-space; ONE estimator for both scans, as TGVN's). E still arrives with
        # the loop's online maps, which this overrides. GUIDED (not joint), the net then takes the
        # side k-space too and forms its guide image with the guide's learned maps (phase-
        # referenced at the target's ACS width), so guide and target share one phase convention
        # -- the online maps' guide image would carry ESPIRiT's.
        self.sens_net = None
        if sens_net is not None:
            from models.learned_smaps import LearnedSmaps
            self.sens_net = LearnedSmaps(**sens_net)
            self.guide_domain = "kspace"
        # guide_net (2026-12-07): the TWO-STAGE control -- a PRETRAINED guide reconstruction net,
        # frozen, run on the accelerated side k-space before anything else sees the guide (load_
        # frozen_guide_net). Guided (not joint) only; the net then takes the side k-space.
        self.guide_net, self.guide_net_spec = None, None
        if guide_net is not None:
            if self.joint:
                raise ValueError("guide_net is the two-stage control of a GUIDED net; a joint net "
                                 "reconstructs its guide itself")
            if self.sens_net is not None:
                raise ValueError("guide_net and sens_net together are not implemented")
            self.guide_net, self.guide_net_spec = load_frozen_guide_net(guide_net)
            self.guide_domain = "kspace"
        # trim_dead (2026-12-11): the sweeps after the output's last read -- trim_dead_layers_
        self.trim_dead = bool(trim_dead)
        if self.trim_dead:
            self.trim_dead_layers_()

    def trim_dead_layers_(self):
        """The output is the last sweep's x (and, joint, g), and each sweep takes its primal step
        FIRST, from the duals the sweep before it left. So the last sweep needs its primal step
        alone, and the one before it only what that step reads: z_t (and its code dual) -- and,
        joint, z_g. Everything else there -- the last sweep's latent step, gates, dual updates,
        A's and K's; the second-to-last's z_s, guided keys and (guided) z_g -- feeds nothing
        (scripts/dead_param_scan.py found exactly these with no gradient). Those steps are skipped
        (GuideSplitLayer.tail) and their parameters become buffers (models/base.py::
        demote_dead_params_; shared ones -- tie_K, tie_A_g, R(s)'s tied transforms, the gate_dK
        gates -- stay). Same output and gradients, same checkpoint keys."""
        from models.base import demote_dead_params_
        K = len(self.layers)
        if K < 2:
            return 0
        last = K - 1
        self.layers[last].tail = 2
        dead = [f"layers.{last}.{n}" for n in ("A_t", "A_g", "W_t", "W_g", "Wh_t", "Wh_g",
                                                "gate_t", "gate_g", "prox_t", "prox_g", "prox_s",
                                                "tau_s", "theta", "prox_x", "prox_gx")
                if getattr(self.layers[last], n, None) is not None]
        if K >= 3:                     # layer 0's duals also serve its cold start: keep them
            pen = K - 2
            self.layers[pen].tail = 1
            names = ["prox_s"]
            if not self.joint:
                names.append("prox_g")
                if not self.layers[pen].tie_adjoint:     # tied: W_g is also Wh_g, which stays
                    names.append("W_g")
            dead += [f"layers.{pen}.{n}" for n in names
                     if getattr(self.layers[pen], n, None) is not None]
        return demote_dead_params_(self, dead)

    def train(self, mode=True):
        super().train(mode)
        if self.guide_net is not None:
            self.guide_net.eval()                         # frozen: always in eval mode
        return self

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
    def _learned_operators(self, y, guide, E, E_g):
        """(E, E_g, guide): E's coil maps replaced by sens_net's; joint, E_g's too (the side
        k-space's own); guided, the guide image formed from the side k-space with ITS learned
        maps, phase-referenced at the target's ACS width."""
        from operators.accessors import set_sensitivity_map
        E = set_sensitivity_map(E, self.sens_net(y))
        if not self.joint:
            if guide is None:
                raise ValueError("a guided GuideSplitNet with sens_net needs the side k-space")
            from models.learned_smaps import sampled_columns
            from operators.fourier import ifftc
            from physics.online_smaps import acs_line_count
            side = guide[:, 0] if guide.dim() == 5 else guide
            if side.shape != y.shape:
                raise ValueError(f"side k-space {tuple(side.shape)} must match the main k-space "
                                 f"{tuple(y.shape)} (guided sens_net takes it as k-space)")
            s_g = self.sens_net(side, acs_lines=acs_line_count(sampled_columns(y)))
            return E, E_g, (s_g.conj() * ifftc(side)).sum(dim=1, keepdim=True)
        if guide is not None:
            side = guide[:, 0] if guide.dim() == 5 else guide
            if E_g is None:
                from models.joint_lggs import JointLGGSNet
                E_g = JointLGGSNet.guide_operator(E, side)
            E_g = set_sensitivity_map(E_g, self.sens_net(side))
        return E, E_g, guide

    def _guide_recon(self, guide, E):
        """The frozen guide net's reconstruction of the accelerated side k-space `guide`, under
        the guide's own online maps from its ACS block, phase-aligned to E's maps -- the operator
        and the maps the guide net was trained with (training/joint_recon.py guide_only)."""
        from operators import FFT2D, Mask, Sense
        from operators.accessors import get_sensitivity_map
        from training.joint_recon import guide_maps
        side = guide[:, 0] if guide.dim() == 5 else guide
        sp = self.guide_net_spec
        maps_g, mask_g = guide_maps(side, get_sensitivity_map(E),
                                    guide_acs_lines=sp["guide_acs_lines"],
                                    online_smaps=sp.get("online_smaps"),
                                    online_smaps_kws=sp.get("online_smaps_kws"))
        E_g = Mask(mask_g) @ FFT2D() @ Sense(maps_g)
        sigma0 = torch.zeros(side.shape[0], 1, 1, 1, device=side.device)
        with torch.no_grad():
            g, _ = self.guide_net(side, E=E_g, sigma=sigma0)
        return g

    def forward(self, y, guide=None, E=None, sigma=None, y_g=None, E_g=None, state=None):
        if E is None:
            E = Identity()
        if self.sens_net is not None:
            E, E_g, guide = self._learned_operators(y, guide, E, E_g)
        if self.guide_net is not None:
            if guide is None:
                raise ValueError("a two-stage GuideSplitNet (guide_net) needs the side k-space")
            guide = self._guide_recon(guide, E)
        h_img = None
        if self.acs_cal is not None:
            if self.joint:
                raise NotImplementedError("acs_cal with joint recon: the guide is not given")
            h_img = self._acs_gain(y, E, guide)           # before preprocessing replaces E
        y_t, E_t, params, post = self._pre(y, E)
        if self.joint:
            if y_g is None and guide is not None:
                # E_g given (joint_recon's guide_smaps="online": the guide's own maps) is kept
                y_g, E_side = self._side_measurement(guide, y, E)
                E_g = E_side if E_g is None else E_g
            if y_g is None:
                raise ValueError("a joint GuideSplitNet needs the guide's measurement: the side "
                                 "k-space as `guide`, or y_g and E_g")
            yg_t, E_g, params_g, post_g = self._pre(y_g, E_g)
            g0 = yg_t
        else:
            if guide is None:
                raise ValueError("a guided GuideSplitNet needs the guide image")
            yg_t, g0 = None, self._prep_guide(guide, y_t)
        h = None if h_img is None else self._to_code_grid(h_img.to(y_t.dtype), y_t)
        planar = self.planar_state_active() and torch.is_complex(y_t)
        if planar:
            # the iterates real [re; im] from here to the read-out (LGGSNet._sweeps does the same)
            y_t, g0 = to_planar(y_t), to_planar(g0)
            yg_t = None if yg_t is None else to_planar(yg_t)
            h = None if h is None else to_planar(h)
            if state is not None:
                state = tuple(to_planar(t) for t in state)
        cache = {}
        # tied A_g, guided: the guide's codes once for the whole net
        Ag = self.layers[0].A_g(g0) if (self.tie_A_g and not self.joint) else None
        if state is None:
            state, cache = self.layers[0].cold_start(y_t, g0, sigma, h, cache, Ag=Ag,
                                                     mix=self.s0_mix)
        ck = self.checkpoint_layers and torch.is_grad_enabled()
        for layer in self.layers:
            if ck:
                state, cache = self._checkpointed(layer, state, y_t, E_t, sigma, yg_t, E_g, h,
                                                  cache, Ag)
            else:
                state, cache = layer(state, y_t, E_t, sigma, y_g=yg_t, E_g=E_g, h=h, cache=cache,
                                     Ag=Ag)
        if planar:
            state = tuple(to_complex(t) for t in state)
        x_hat = post(state[0], params)
        if self.joint:
            return x_hat, {"guide_recon": post_g(state[1], params_g), "state": state}
        return x_hat, state

    @staticmethod
    def _side_measurement(side, y, E):
        """(y_g, E_g) from the side k-space: E with its mask swapped for the side's sampled lines,
        the same coil maps (JointLGGSNet.guide_operator)."""
        from models.joint_lggs import JointLGGSNet
        if side.dim() == 5:
            if side.shape[1] != 1:
                raise ValueError(f"joint GuideSplitNet takes one side scan, got {side.shape[1]}")
            side = side[:, 0]
        if side.shape != y.shape:
            raise ValueError(f"side k-space {tuple(side.shape)} must match the main k-space "
                             f"{tuple(y.shape)}: the guide shares the target's coil maps")
        return side, JointLGGSNet.guide_operator(E, side)

    @staticmethod
    def planar_state_active():
        """Carry the iterates planar? The process-wide switch LGGS uses (`training.planar_state`,
        IMMAP_PLANAR_STATE; models/mg_lpds.py::set_planar_state). Changes no parameter and, to
        fp roundoff, no output or gradient."""
        from models.mg_lpds import MGLPDSNet
        return bool(MGLPDSNet.PLANAR_STATE)

    @staticmethod
    def _checkpointed(layer, state, y_t, E_t, sigma, y_g, E_g, h, cache, Ag=None):
        """One layer under a non-reentrant checkpoint (recomputed in the backward). The latent
        prox's cache (adjacencies and refresh counter) goes in as a COPY: the recompute starts
        from the same cache as the forward did, so it builds or reuses the same adjacency."""
        def f(*st):
            return layer(st, y_t, E_t, sigma, y_g=y_g, E_g=E_g, h=h, cache=dict(cache), Ag=Ag)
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
                f"gate_dK={L.gate_dK}, direct={L.direct}, tie_A_g={self.tie_A_g}, "
                f"tie_K={self.tie_K}, gate={L.use_gate}, tie_adjoint={L.tie_adjoint}, "
                f"sym_keys={L.sym_keys}, guide_logit0={self.guide_logit0}, "
                f"residual={L.residual}, code_l1={L.code_l1}, "
                f"sens_net={self.sens_net is not None}, guide_net={self.guide_net is not None}, "
                f"params={n}")


def load_frozen_guide_net(spec):
    """GuideSplitNet(guide_net=spec)'s frozen first stage: spec = {"model": {"type", "params"}
    (the guide run's model block), "ckpt": its net_bestval.ckpt, "guide_acs_lines",
    "online_smaps", "online_smaps_kws"} -> (net, spec). Its weights are part of the outer net's
    state dict, so a trained two-stage net reloads them with the rest; the checkpoint must still
    exist when the net is built."""
    from models import build_model
    if not isinstance(spec, dict) or "ckpt" not in spec or "model" not in spec:
        raise ValueError(f"guide_net must be {{'model': ..., 'ckpt': ..., 'guide_acs_lines': ...}}"
                         f", got {spec!r}")
    if not int(spec.get("guide_acs_lines") or 0):
        raise ValueError("guide_net calibrates the guide's maps on its ACS block: set "
                         "guide_acs_lines > 0")
    net = build_model({"model": spec["model"]})
    sd = torch.load(spec["ckpt"], map_location="cpu", weights_only=False)
    net.load_state_dict(sd["model_state_dict"])
    for q in net.parameters():
        q.requires_grad_(False)
    return net.eval(), dict(spec)
