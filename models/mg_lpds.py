"""
Multigrid Learned Primal-Dual Splitting.

PyTorch port of Sljiva's `src/networks/mg_lpds.jl`.  Where `models/multigrid.py`
applies FAS to the single-variable synthesis problem of CDLNet/LISTA, this
applies it to the SADDLE-POINT problem solved by LPDS:

    min_x max_z  f(x) + <A x, z> - g*(z),        f(x) = 1/2 ||E x - y||^2

Why this is not `VCycle` with a different smoother
---------------------------------------------------
The propagated state is a pair, and the two halves live on different grids:

    x -- primal, IMAGE grid,  C channels, never widened
    z -- dual,   LATENT grid, M channels, widened per level

so a V-cycle has to restrict BOTH, form TWO corrections, and apply TWO
coarse-correction steps:

    pi_x = ( grad f_c(Rx) + A_c^T Rz )          - R( grad f_f(x) + A_f^T z )
    pi_z = ( Rz - prox_{g*_c}(Rz + A_c Rx) )    - R( z - prox_{g*_f}(z + A_f x) )

    x <- x + alpha_x * P(wx_c - x_c)     alpha_x: per-channel scale on C
    z <- z + alpha_z * P(wz_c - z_c)     alpha_z: (M*widen -> M) 1x1 conv

`models/multigrid.py::VCycle` carries one `pi` and one `alpha`, so it cannot
host this; `PDVCycle` below is the primal-dual sibling, not a subclass.

Note the asymmetry in the corrections: `pi_x` is a residual of the primal
GRADIENT, `pi_z` a FIXED-POINT residual of the dual map (`z - prox_{g*}(...)`).
A saddle-point problem has no single objective whose subgradient could serve as
both -- which is exactly why `ObjectiveDownsample` does not generalise.

Not ported (deliberately, see docs/multigrid_port.md)
-----------------------------------------------------
* the GUIDED prox variant.  The GROUP prox is supported: `window > 1` plus
  `Mh` puts a `GroupThreshold` in `LPDSLayer`'s prox slot, which is the real
  GroupLPDS -- a primal-dual sweep with nonlocal thresholding, extrapolation
  and all.  Reach it through `MGGroupLPDS` in `models/__init__.py`.

  `MGGroupLPDS` PREVIOUSLY meant `MGCDLNet(dual=True, W>1, Mh)`: a LISTA
  layer -- ONE variable, no `(x, z)` pair, no `tau`/`theta` extrapolation --
  whose only LPDS-like feature was the Fenchel prox. That reading is gone; the
  registry rejects its keys (`W`, `eta0`, `dual`) with a migration message.
  The ungrouped `MGLPDS` still means the LISTA-layer version.
* `SensitivityNet`.  `mg_lpds.jl` makes it a no-op whenever `use_smaps=true`,
  which is what every reference config and this repo's pipeline use (the maps
  come from the dataset).  `MGLPDSNet` takes the maps through `E`, so adding a
  sensitivity network later means estimating them and calling
  `operators.accessors.set_sensitivity_map` before the unroll -- one seam, in
  `forward`, marked below.
"""

from __future__ import annotations

import copy
import os

import torch
import torch.nn as nn

from models.base import batched_projection, project_conv, set_weight
from models.components import to_complex, to_planar
from models.level_trace import LevelTraceMixin
from models.lpds import LPDSLayer, LPDSStack, make_lpds_layer, trim_dead_lpds_layers_
from models.multigrid import (_ChannelScale, identity_widen_weight,
                              widen_filter, widen_prox_)
from models.prox import FenchelProx, GroupThreshold, PixelConv, SoftThreshold
from operators.coarse import COARSE_OPS, coarsen
from operators.identity import Identity
from operators.resample import (GridTransfer, _check_filter, prolong,
                                restrict, restrict_noise)
from preprocessing.image import post_process, pre_process
from preprocessing.kspace import _pad_complex, kspace_post_process, kspace_pre_process
from models.cg_init import CGInit, ram_signal_level


# ===========================================================================
#  weight transfer, fine -> coarse
# ===========================================================================
def first_pd_layer(module):
    """The `LPDSLayer` a level presents to its parent."""
    if isinstance(module, LPDSLayer):
        return module
    if isinstance(module, LPDSStack):
        return first_pd_layer(module.first)
    if isinstance(module, PDVCycle):
        return module.lpdsA.first
    raise TypeError(f"no LPDSLayer inside {type(module).__name__}")


@torch.no_grad()
def _copy_widened_layer(coarse, fine, widen):
    set_weight(coarse.analysis, widen_filter(fine.analysis.weight, widen))
    set_weight(coarse.synthesis, widen_filter(fine.synthesis.weight, widen))
    widen_prox_(coarse.prox, fine.prox, widen)
    # tau / theta live on the PRIMAL channels, which are never widened, so they
    # transfer verbatim rather than being tiled.
    coarse.tau.load_state_dict(fine.tau.state_dict())
    coarse.theta.load_state_dict(fine.theta.state_dict())


@torch.no_grad()
def preload_pd_with_widening(coarse, fine_layer, widen):
    """Initialise a coarse level from the fine level's filters, widened.

    Recurses, so the whole hierarchy descends from one spectrally-normalised
    dictionary rather than independent random draws -- the same invariant
    `models/multigrid.py::preload_with_widening` maintains.
    """
    if isinstance(coarse, LPDSStack):
        for layer in coarse.layers:
            _copy_widened_layer(layer, fine_layer, widen)
    elif isinstance(coarse, PDVCycle):
        for layer in coarse.lpdsA.layers:
            _copy_widened_layer(layer, fine_layer, widen)
        coarse.lpdsB.load_state_dict(coarse.lpdsA.state_dict())
        preload_pd_with_widening(coarse.mglayer, coarse.lpdsA.first, coarse.widen)
        coarse.retie_dF()
    else:
        raise TypeError(f"cannot preload into {type(coarse).__name__}")


# ===========================================================================
#  Delta dF -- restriction + the two FAS corrections
# ===========================================================================
#: How the DUAL FAS correction is formed and applied (`fas_dual`). The primal
#: is the same under all three: its step has no prox, so a gradient residual
#: subtracted inside and a fixed-point residual added after coincide.
#:
#:   "legacy"       pi_z = r_c(Rz) - R r(z),  r(z) = z - prox_{g*}(z + A x),
#:                  subtracted INSIDE the prox -- what this port and
#:                  `mg_lpds.jl:127` have always done. Not coherent: with a
#:                  zero fine residual the coarse dual still moves (in the
#:                  linear regime by 2 A_c x_c).
#:   "fixed_point"  option A -- FAS on the fixed-point equation. Same pi_z,
#:                  ADDED after the prox: z+ = prox(z + A_c xbar) + pi_z. With
#:                  the fine residual zero the coarse sweep stays put, always.
#:   "gradient"     option B -- FAS on the optimality condition (a tilt of the
#:                  coarse dual). pi_z = d_c(Rx, Rz) - R d(x, z), with the dual
#:                  gradient d = A x - Pi_{N(z)}(A x) (the subgradient of g* at z
#:                  nearest A x; `SoftThreshold.normal_cone`), subtracted
#:                  INSIDE. Coherent while R z lies in the coarse dual set;
#:                  local (elementwise) prox only.
#:
#: Changes no parameter: any checkpoint loads under any of them (as a
#: diagnostic -- a net trained under one has learned around it).
FAS_DUAL = ("legacy", "fixed_point", "gradient")


def _check_fas_dual(mode):
    if mode not in FAS_DUAL:
        raise ValueError(f"fas_dual must be one of {FAS_DUAL}, got {mode!r}")
    return mode


#: Which operators `PDObjectiveDownsample` forms the FAS residuals with
#: (`fas_copies`):
#:
#:   "untied"  its own copies of the first fine layer's (F_1) and the first
#:             coarse layer's (C_1) analysis / synthesis / prox -- equal at
#:             construction, trained apart after (this port and
#:             `mg_lpds.jl:164-165` have always done this). The first coarse
#:             sweep then steps by R r_fine + (D_{C_1} - D^dF_c) z_c: the drift
#:             between the copy and C_1 enters the coarse level as if it were
#:             fine-level residual, and no dual placement is coherent after
#:             training (12d on mglpds_R8: 71% of that step, 99.7% of its
#:             near-Nyquist part).
#:   "tied"    F_1's and C_1's own modules: the drift is zero by construction
#:             and the first coarse step is -tau R r_fine. Fine and coarse
#:             filters stay independent; only the downsampler's private copies
#:             go (22% of mg81v6's parameters). The fine tie to F_1 is a
#:             convention -- every fine sweep has its own weights.
#:
#: Not interchangeable on a checkpoint: an "untied" one cannot load "tied"
#: (`MGLPDSNet.load_state_dict` refuses), a "tied" one loads "untied".
FAS_COPIES = ("untied", "tied")


def _check_fas_copies(mode):
    if mode not in FAS_COPIES:
        raise ValueError(f"fas_copies must be one of {FAS_COPIES}, got {mode!r}")
    return mode


#: Which fine residual a NESTED level restricts (`fas_parent_pi`). A level
#: below the finest solves its own tilted problem, r(x, z) = pi, so what it
#: hands down is the residual OF THAT PROBLEM, r - pi:
#:
#:     pi^{l+1} = r_{l+1}(R u_l) - R( r_l(u_l) - pi^l )       (MGProx line 6)
#:
#:   False  restrict r_l alone -- what this port and `mg_lpds.jl` have always
#:          done. Exact at l = 0 (pi^0 = 0), so a two-level net is unaffected;
#:          from level 2 down it adds a spurious R pi^l to the tilt, so a SOLVED
#:          level 1 still moves level 2. pi^1 measures the fine / coarse
#:          operator mismatch, which grows as the coarse filters train away
#:          from their widened-fine init.
#:   True   subtract pi^l first, in the residual the level's sweeps iterate:
#:          primal r_x - pi_x for every mode; dual
#:            "fixed_point"  (z - prox(z + A x)) - pi_z
#:            "gradient"     w - Pi_{N(z)}(w),  w = A x - pi_z  (the tilt goes
#:                           INSIDE the projection: zero exactly at the tilted
#:                           saddle point, which d(x, z) - pi_z is not)
#:            "legacy"       z - prox(z + A x - pi_z)
#:
#: Changes no parameter: any checkpoint loads under either value.
def _check_fas_parent_pi(flag):
    if not isinstance(flag, bool):
        raise ValueError(f"fas_parent_pi must be true or false, got {flag!r}")
    return flag


#: The coarse-correction steps `alpha_x`, `alpha_z` (`alpha_mode`). Multigrid
#: takes the correction P(w_c - u_c) with a step >= 0 -- exactly 1 for a
#: Galerkin coarse operator solved exactly, a line-searched theta >= 0 in
#: MGProx / Guerra-Valkonen, one step for primal AND dual -- never a learned,
#: signed gate:
#:
#:   "free"   learned per channel, unconstrained (signed). Every net before
#:            2026-10-26. Trained nets drive the L1 -> L0 step to ~0 (the coarse
#:            levels become dead branches the loss no longer constrains) or
#:            far above 1 (vtxBnest: ~5 at L2 -> L1, amplifying a timid solve).
#:   "clamp"  learned per channel, projected into `alpha_range` (default
#:            [0, 1]: the line-search reading, backtracking from the full step)
#:            by `project` after every step. Can still reach 0.
#:   "fixed"  exactly 1, not learned (`alpha0` ignored): the classical full
#:            correction. The coarse level's change always reaches the output,
#:            so a useless coarse solve costs the loss directly.
#:
#: Same parameter shapes in every mode, so any checkpoint loads under any mode
#: (a diagnostic, like `set_fas_dual`). "clamp" / "fixed" need widen == 1,
#: where alpha_z is a per-channel scale; with widen > 1 it is a channel-mixing
#: 1x1 conv with no step-size reading.
#:
#: `alpha_z_zero=True` (exp19, 2026-11-01) removes the DUAL correction at every level
#: and leaves alpha_x to `alpha_mode`. A z correction reaches the image through
#: B_f alpha_z P(delta z), so a smooth coarse envelope times the fine atoms can carry
#: detail no primal correction could: P low-passes delta x, but not B_f. The coarse dual
#: still runs, and shapes the primal correction through x_c's sweeps; only its way back
#: up is gone. Same parameters, so a checkpoint loads either way (a diagnostic).
ALPHA_MODES = ("free", "clamp", "fixed")
DEFAULT_ALPHA_RANGE = (0.0, 1.0)


def _check_alpha_mode(mode, alpha_range, widen):
    if mode not in ALPHA_MODES:
        raise ValueError(f"alpha_mode must be one of {ALPHA_MODES}, got {mode!r}")
    # hi = None: a floor with no ceiling, since a JSON config cannot hold infinity
    lo, hi = alpha_range or DEFAULT_ALPHA_RANGE
    lo, hi = float(lo), float("inf") if hi is None else float(hi)
    if not lo <= hi:
        raise ValueError(f"alpha_range must be [lo, hi] with lo <= hi, got {alpha_range!r}")
    if mode != "free" and int(widen) != 1:
        raise ValueError(f"alpha_mode={mode!r} needs widen == 1 (alpha_z is a per-channel "
                         f"step only then); got widen={widen}")
    return mode, (lo, hi)


#: `lam_level_scale` (exp20, 2026-11-02) multiplies the initial threshold by this per
#: level down, so L_l starts at lam0 * scale^l. Asking F_c(x_c) ~ F(P x_c) / 4 of an edge
#: seen with the same filters gives lam_c = lam / 2: the edge has half the coarse pixels,
#: so ||A^H P x_c||_1 ~ 2 ||A_c^H x_c||_1. The noise term already scales, through sigma_c =
#: 0.41 sigma, and starts at 0; the constant term does not, so 1.0 (every net before exp20)
#: leaves it 2x too large at L1 and 4x at L2. Init only: thresholds stay learned and the
#: parameters are the same, so any checkpoint loads whatever this was.
def _check_lam_level_scale(scale):
    scale = float(scale)
    if not scale > 0:
        raise ValueError(f"lam_level_scale must be positive, got {scale}")
    return scale


def _check_alpha_z_zero(flag, widen):
    if not isinstance(flag, bool):
        raise ValueError(f"alpha_z_zero must be true or false, got {flag!r}")
    if flag and int(widen) != 1:
        raise ValueError(f"alpha_z_zero needs widen == 1, got widen={widen}")
    return flag


class _StepScale(_ChannelScale):
    """`_ChannelScale` whose weight is a multigrid step: projected into
    [lo, hi] by `project_` ("clamp"), or held at 1 ("fixed") or at 0 ("zero",
    `alpha_z_zero`) and not learned.
    Same parameter as `_ChannelScale`, so checkpoints are interchangeable."""

    def __init__(self, channels, gain, mode, alpha_range):
        super().__init__(channels, {"fixed": 1.0, "zero": 0.0}.get(mode, gain))
        self.mode, self.lo, self.hi = mode, float(alpha_range[0]), float(alpha_range[1])
        if mode in ("fixed", "zero"):
            self.weight.requires_grad_(False)
        elif mode == "clamp":
            self.project_()

    def forward(self, x):
        if self.mode == "fixed":            # exactly 1, whatever a loaded checkpoint holds
            return x
        if self.mode == "zero":
            return torch.zeros_like(x)
        return super().forward(x)

    @torch.no_grad()
    def project_(self):
        if self.mode == "clamp":
            self.weight.clamp_(self.lo, self.hi)
        elif self.mode == "fixed":
            self.weight.fill_(1.0)
        elif self.mode == "zero":
            self.weight.fill_(0.0)

    def extra_repr(self):
        return (f"mode={self.mode}" + (f", range=[{self.lo:g}, {self.hi:g}]"
                                       if self.mode == "clamp" else ""))


class PDObjectiveDownsample(nn.Module):
    """Restrict `(x, z, y, E, sigma)` and form `(pi_x, pi_z)`.

    Owns its own copies of the fine and coarse analysis / synthesis / prox --
    tied to the enclosing smoothers at construction, untied by training, since
    this is evaluated once per V-cycle at a fixed point and can afford to
    specialise.
    """

    def __init__(self, fine_layer, coarse_layer, widen=1, julia_compat=False,
                 transfer_filter=None, transfer=None, coarse_op="galerkin",
                 fas_dual="legacy", fas_copies="untied", fas_parent_pi=False):
        super().__init__()
        self.widen = int(widen)
        self.julia_compat = bool(julia_compat)
        self.coarse_op = coarse_op
        self.fas_dual = _check_fas_dual(fas_dual)
        self.fas_copies = _check_fas_copies(fas_copies)
        self.fas_parent_pi = _check_fas_parent_pi(fas_parent_pi)
        self.is_complex = bool(getattr(fine_layer, "is_complex", True))
        self.transfer_filter = _check_filter(transfer_filter)
        # LATENT-grid transfer, shared with the enclosing V-cycle. Only the
        # DUAL variable z lives there; the primal x is on the image grid and
        # keeps the fixed filter, alongside y / E / sigma.
        self.transfer = transfer

        # "untied": private copies, equal to the layers' at construction and
        # trained on their own after. "tied": the layers' OWN modules, so the
        # coarse residual inside pi_x / pi_z is computed with exactly the
        # operators the coarse level's first sweep applies (see FAS_COPIES).
        own = (lambda m: m) if self.fas_copies == "tied" else copy.deepcopy
        self.analysis_fine = own(fine_layer.analysis)
        self.synthesis_fine = own(fine_layer.synthesis)
        self.prox_fine = own(fine_layer.prox)
        self.analysis_coarse = own(coarse_layer.analysis)
        self.synthesis_coarse = own(coarse_layer.synthesis)
        self.prox_coarse = own(coarse_layer.prox)

        M_fine, M_coarse = fine_layer.M, coarse_layer.M
        if M_coarse == M_fine:
            self.widen_z = nn.Identity()
        else:
            self.widen_z = PixelConv(M_fine, M_coarse)
            with torch.no_grad():
                self.widen_z.weight.copy_(
                    identity_widen_weight(M_coarse, M_fine, self.widen))

    def forward(self, x, z, y, E, sigma, cache, static=None, pi=None):
        """`pi` is the fine level's OWN tilt `(pi_x, pi_z)` from its parent
        (None at the finest); used only under `fas_parent_pi` (see there)."""
        R = dict(julia_compat=self.julia_compat, filter=self.transfer_filter)
        # planar STATE: real tensors, [re; im] stacked (see LPDSLayer.forward)
        planar = getattr(self, "is_complex", True) and not x.is_complex()

        gradient = self.fas_dual == "gradient"
        pi_x, pi_z = (None, None) if pi is None or not \
            getattr(self, "fas_parent_pi", False) else pi

        # ---- fine-level primal-dual residual --------------------------------
        # primal:  grad f(x) + A^T z  [- pi_x]
        rx_fine = gram_or_x(E, x, planar) - y + self.synthesis_fine(z)
        if pi_x is not None:
            rx_fine = rx_fine - pi_x
        # dual: the FIXED-POINT residual z - prox_{g*}(z + A x) ("legacy",
        # "fixed_point"), or the dual GRADIENT A x - Pi_{N(z)}(A x) ("gradient");
        # with a parent tilt, the residual of the map the sweeps iterate
        Ax = self.analysis_fine(x)
        if gradient:
            w = Ax if pi_z is None else Ax - pi_z
            rz_fine = w - self.prox_fine.normal_cone(z, w, sigma)
        else:
            inside = pi_z is not None and self.fas_dual == "legacy"
            zhat, cache["_dF_fine"] = self.prox_fine(
                z + Ax - pi_z if inside else z + Ax, sigma,
                cache.setdefault("_dF_fine", {}))
            rz_fine = z - zhat
            if pi_z is not None and not inside:
                rz_fine = rz_fine - pi_z

        # ---- restriction: x and y on the image grid, z on the latent grid ----
        # IMAGE path -- the primal variable and its residual sit on the same
        # grid as y and E, so they coarsen with the fixed filter. Learning here
        # would be learning the coarse forward model.
        x_c = restrict(x, **R)
        Rrx = restrict(rx_fine, **R)

        # LATENT path -- the dual variable and its residual.
        if self.transfer is not None:
            z_c = self.widen_z(self.transfer.restrict(z))
            Rrz = self.widen_z(self.transfer.restrict(rz_fine))
        else:
            z_c = self.widen_z(restrict(z, **R))
            Rrz = self.widen_z(restrict(rz_fine, **R))

        y_c, E_c, sigma_c = _restrict_measurement(y, E, sigma, R, static,
                                                  self.coarse_op)

        # ---- coarse-level primal-dual residual ------------------------------
        # Handed on to the coarse level, whose first sweep needs the same Gram.
        gram_x_c = gram_or_x(E_c, x_c, planar)
        rx_coarse = gram_x_c - y_c + self.synthesis_coarse(z_c)
        Ax_c = self.analysis_coarse(x_c)
        if gradient:
            rz_coarse = Ax_c - self.prox_coarse.normal_cone(z_c, Ax_c, sigma_c)
        else:
            zhat_c, cache["_dF_coarse"] = self.prox_coarse(
                z_c + Ax_c, sigma_c, cache.setdefault("_dF_coarse", {}))
            rz_coarse = z_c - zhat_c

        return (x_c, z_c, rx_coarse - Rrx, rz_coarse - Rrz, y_c, E_c, sigma_c,
                gram_x_c)

    @torch.no_grad()
    def project_(self):
        for m in (self.analysis_fine, self.synthesis_fine,
                  self.analysis_coarse, self.synthesis_coarse):
            project_conv(m)
        # The thresholds too: `MGLPDSNet.project` stops at a module that
        # defines `project_`, so this one has to cover its whole subtree.
        for m in (self.prox_fine, self.prox_coarse):
            if hasattr(m, "project_"):
                m.project_()


def _set_layer_fas_dual(module, mode):
    for m in module.modules():
        if isinstance(m, LPDSLayer):
            m.fas_dual = mode


def set_fas_dual(model, mode):
    """Point every dual FAS correction of a BUILT `model` at `mode` -> the
    previous mode. Changes no parameter, so it is a diagnostic on a trained
    net (which learned around its own mode), not a retraining."""
    mode = _check_fas_dual(mode)
    if mode == "gradient":
        _check_gradient_fas_proxes(model)
    owners = [m for m in model.modules()
              if isinstance(m, (MGLPDSNet, PDVCycle, PDObjectiveDownsample))]
    if not owners:
        raise ValueError(f"{type(model).__name__} has no V-cycle")
    prev = owners[0].fas_dual
    for m in owners:
        m.fas_dual = mode
    _set_layer_fas_dual(model, mode)
    return prev


def set_fas_parent_pi(model, flag):
    """`set_fas_dual`'s sibling for `fas_parent_pi` -> the previous value. A
    diagnostic on a trained net, like it."""
    flag = _check_fas_parent_pi(flag)
    owners = [m for m in model.modules()
              if isinstance(m, (MGLPDSNet, PDVCycle, PDObjectiveDownsample))]
    if not owners:
        raise ValueError(f"{type(model).__name__} has no V-cycle")
    prev = getattr(owners[0], "fas_parent_pi", False)
    for m in owners:
        m.fas_parent_pi = flag
    return prev


def _check_gradient_fas_proxes(model):
    bad = {type(m.prox).__name__ for m in model.modules()
           if isinstance(m, FenchelProx) and not hasattr(m.prox, "normal_cone")}
    if bad:
        raise ValueError(f"fas_dual='gradient' needs the dual set's normal cone, which "
                         f"{sorted(bad)} does not provide (local prox only, window=1)")


def gram_or_x(E, x, planar=False):
    if E is None or isinstance(E, Identity):
        return x
    if planar:                                  # see models/lpds.py::gram
        return to_planar(E.gram(to_complex(x)))
    return E.gram(x)


SCALE_STATS = ("p99", "ram")


def _check_scale_norm(v):
    if v is None or v is False:
        return None
    if v is True:
        return "ram"
    if v not in SCALE_STATS:
        raise ValueError(f"scale_norm must be false, true (= 'ram') or one of {SCALE_STATS}, "
                         f"got {v!r}")
    return v


@torch.no_grad()
def scale_statistic(y, E, kind):
    """The per-image scale `scale_norm` divides by, (B,). Homogeneous of degree 1 in y,
    so the net stays exactly scale-equivariant; it depends on y only, never on a weight."""
    if kind == "ram":
        return ram_signal_level(y)
    if kind == "p99":
        B = y.shape[0]
        xa = E.adjoint(y) if not isinstance(E, Identity) else y
        mag = xa.abs().reshape(B, -1).float()
        if isinstance(E, Identity):
            g = torch.ones(B, device=y.device)
        else:
            g = E.adjoint(E(torch.ones_like(xa))).real.reshape(B, -1).mean(1).float()
        return torch.quantile(mag, 0.99, dim=1) / g.clamp_min(1e-12)
    raise ValueError(f"unknown scale statistic {kind!r}")


def _scale_sigma(sigma, s):
    """`sigma / s` per image, for `scale_norm`: sigma a float, a 0-d tensor, (B,),
    (B, 1, 1, 1) or a (B, 1, H, W) map; s is (B,). None stays None (noise-blind)."""
    if sigma is None:
        return None
    sig = torch.as_tensor(sigma, device=s.device, dtype=s.dtype)
    if sig.dim() <= 1:
        return sig / s
    return sig / s.view(-1, *([1] * (sig.dim() - 1)))


def _restrict_measurement(y, E, sigma, R, static, coarse_op="galerkin"):
    """Coarsen `(y, E, sigma)` -- the parts of the level that never move.

    `coarse_op` picks the coarse forward model (operators/coarse.py):
    "galerkin" is `E . P`, whose Gram runs the FINE multicoil FFTs at every
    level; "rediscretize" poses the SENSE model on the coarse grid itself
    (restricted maps, centre-cropped mask, coarse FFTs), falling back to
    Galerkin for an operator it cannot express. `y_c` stays `restrict(y~)`
    either way: it enters the coarse level only through the FAS correction
    `pi_x = (G_c x_c - y_c + ...) - R(G x - y + ...)`, where it cancels, so
    only the coarse GRAM differs between the two.

    These depend on the measurement alone, not on the iterate, so the `K_outer`
    V-cycles at a level all want the same three objects and were each building
    their own.  `static` is a per-forward-pass slot threaded down the cache
    tree; the memo is guarded by object identity, so a miss costs exactly the
    recomputation it was trying to avoid and can never return the wrong grid.
    """
    key = (id(y), id(E), id(sigma))
    if static is not None:
        hit = static.get("_measurement")
        if hit is not None and hit[0] == key:
            return hit[1]

    val = (restrict(y, **R), coarsen(E, coarse_op, filter=R["filter"]),
           restrict_noise(sigma, **R))
    if static is not None:
        # The memo holds `val` alive, which is what keeps the ids in the next
        # level's key valid for the rest of the pass.
        static["_measurement"] = (key, val)
    return val


# ===========================================================================
#  the primal-dual V-cycle
# ===========================================================================
class PDVCycle(nn.Module):
    """One primal-dual V-cycle, recursive at construction time.

    Interchangeable with `LPDSStack`: same
    `(state, y_tilde, E, sigma, pi, cache)` signature, so either can be a
    level's `mglayer`.
    """

    def __init__(self, iters, C, M, widen=1, alpha0=1e-1, julia_compat=False,
                 spectral_init=True, transfer_filter=None,
                 learn_transfer=False, coarse_op="galerkin", fas_dual="legacy",
                 fas_copies="untied", fas_parent_pi=False, alpha_mode="free",
                 alpha_range=None, alpha_z_zero=False, lam_level_scale=1.0, **layer_kws):
        super().__init__()
        assert len(iters) >= 2, "a V-cycle needs at least two levels"
        self.alpha_mode, self.alpha_range = _check_alpha_mode(alpha_mode, alpha_range, widen)
        self.alpha_z_zero = _check_alpha_z_zero(alpha_z_zero, widen)
        if coarse_op not in COARSE_OPS:
            raise ValueError(f"coarse_op must be one of {COARSE_OPS}, got {coarse_op!r}")
        self.coarse_op = coarse_op
        self.fas_dual = _check_fas_dual(fas_dual)
        self.fas_copies = _check_fas_copies(fas_copies)
        self.fas_parent_pi = _check_fas_parent_pi(fas_parent_pi)
        assert iters[0] % 2 == 0, \
            f"non-coarsest level iters must be even, got {iters[0]}"
        self.widen = int(widen)
        self.C, self.M = int(C), int(M)
        self.julia_compat = bool(julia_compat)
        # Resolved once, at construction: a V-cycle built inside a
        # `use_filter` block keeps that filter for the rest of its life, so a
        # checkpoint records which ablation arm produced it.
        self.transfer_filter = _check_filter(transfer_filter)
        self.learn_transfer = bool(learn_transfer)

        # One latent-grid kernel per level, shared between this level's dual
        # restriction (inside dF) and its dual prolongation (in forward), so
        # the two stay exact transposes while training moves them. channels=1
        # because `widen_z` / `alpha_z` change the channel count in between --
        # see the note in models/multigrid.py::VCycle.
        self.transfer = None
        if learn_transfer:
            if not torch.is_tensor(self.transfer_filter) and \
                    self.transfer_filter == "legacy":
                raise ValueError(
                    "learn_transfer=True is incompatible with "
                    "transfer_filter='legacy': its restriction and "
                    "prolongation are not transposes, so there is no single "
                    "kernel to learn. Pick any other filter to start from.")
            self.transfer = GridTransfer(channels=1, filter=self.transfer_filter,
                                         learn=True)

        half = iters[0] // 2
        self.lpdsA = LPDSStack(half, lambda: make_lpds_layer(
            C, M, spectral_init=spectral_init, **layer_kws))
        self.lpdsB = copy.deepcopy(self.lpdsA)

        # Only the DUAL channels widen; the primal stays at C.
        M_c = M * self.widen
        # The group prox's attention width has to widen WITH the dual channels.
        # `widen_prox_` tiles Walpha/Wbeta/Wtheta/Wphi by `widen` along both
        # channel axes, so a coarse prox left at the fine Mh is the wrong shape
        # and `preload_pd_with_widening` dies on the copy. `VCycle` already
        # does this; PDVCycle did not, which stayed invisible while widen == 1.
        coarse_kws = dict(layer_kws)
        if coarse_kws.get("Mh") is not None:
            coarse_kws["Mh"] = int(coarse_kws["Mh"]) * self.widen
            pk = dict(coarse_kws.get("prox_kws") or {})
            if pk.get("Mh") is not None:
                pk["Mh"] = int(pk["Mh"]) * self.widen
                coarse_kws["prox_kws"] = pk
        lam_level_scale = _check_lam_level_scale(lam_level_scale)
        if lam_level_scale != 1.0:
            # The thresholds are not preloaded from the fine level, so this is what they start at.
            coarse_kws["lam0"] = coarse_kws["lam0"] * lam_level_scale
            pk = dict(coarse_kws.get("prox_kws") or {})
            if "tau0" in pk:
                pk["tau0"] = pk["tau0"] * lam_level_scale
            coarse_kws["prox_kws"] = pk

        if len(iters) > 2:
            self.mglayer = PDVCycle(iters[1:], C, M_c, widen=self.widen,
                                    alpha0=alpha0, julia_compat=julia_compat,
                                    spectral_init=False,
                                    transfer_filter=self.transfer_filter,
                                    learn_transfer=learn_transfer,
                                    coarse_op=coarse_op, fas_dual=fas_dual,
                                    fas_copies=fas_copies,
                                    fas_parent_pi=fas_parent_pi,
                                    alpha_mode=alpha_mode, alpha_range=alpha_range,
                                    alpha_z_zero=alpha_z_zero,
                                    lam_level_scale=lam_level_scale, **coarse_kws)
        else:
            self.mglayer = LPDSStack(iters[1], lambda: make_lpds_layer(
                C, M_c, spectral_init=False, **coarse_kws))

        preload_pd_with_widening(self.mglayer, self.lpdsA.first, self.widen)

        self.dF = PDObjectiveDownsample(self.lpdsA.first,
                                        first_pd_layer(self.mglayer),
                                        widen=self.widen,
                                        julia_compat=julia_compat,
                                        transfer_filter=self.transfer_filter,
                                        transfer=self.transfer,
                                        coarse_op=coarse_op, fas_dual=fas_dual,
                                        fas_copies=fas_copies,
                                        fas_parent_pi=fas_parent_pi)
        # The coarse sweeps apply pi_z; their placement follows the mode.
        _set_layer_fas_dual(self.mglayer, fas_dual)

        # Two coarse-correction steps. "free" (the default, every net before
        # 2026-10-26): signed, unclamped. "clamp" / "fixed": multigrid steps,
        # see ALPHA_MODES -- `MGLPDSNet.project` reaches them through their own
        # `project_`.
        if self.alpha_mode == "free":
            self.alpha_x = _ChannelScale(C, alpha0)
        else:
            self.alpha_x = _StepScale(C, alpha0, self.alpha_mode, self.alpha_range)
        if self.alpha_z_zero:
            self.alpha_z = _StepScale(M, alpha0, "zero", self.alpha_range)
        elif self.widen == 1:
            self.alpha_z = (_ChannelScale(M, alpha0) if self.alpha_mode == "free" else
                            _StepScale(M, alpha0, self.alpha_mode, self.alpha_range))
        else:
            self.alpha_z = PixelConv(M_c, M)
            with torch.no_grad():
                self.alpha_z.weight.copy_(
                    identity_widen_weight(M, M_c, self.widen, gain=alpha0))

    # -- construction-time weight tying -------------------------------------
    @torch.no_grad()
    def retie_dF(self):
        if self.dF.fas_copies == "tied":         # dF holds the layers' own modules
            return
        fine, coarse = self.lpdsA.first, first_pd_layer(self.mglayer)
        self.dF.analysis_fine.load_state_dict(fine.analysis.state_dict())
        self.dF.synthesis_fine.load_state_dict(fine.synthesis.state_dict())
        self.dF.prox_fine.load_state_dict(fine.prox.state_dict())
        self.dF.analysis_coarse.load_state_dict(coarse.analysis.state_dict())
        self.dF.synthesis_coarse.load_state_dict(coarse.synthesis.state_dict())
        self.dF.prox_coarse.load_state_dict(coarse.prox.state_dict())

    # -- forward ------------------------------------------------------------
    def forward(self, state, y_tilde, E=None, sigma=None, pi=None, cache=None):
        if cache is None:
            cache = {}
        static = cache.setdefault("_static", {})

        # pre-smooth (pi from the parent level, if any)
        state, cache = self.lpdsA(state, y_tilde, E=E, sigma=sigma, pi=pi,
                                  cache=cache)
        x, z = state

        # restrict + the two FAS corrections (net of this level's own pi,
        # under fas_parent_pi)
        (x_c, z_c, pi_x, pi_z, y_c, E_c, sigma_c,
         gram_x_c) = self.dF(x, z, y_tilde, E, sigma, cache, static, pi=pi)

        # recurse -- the coarse level keeps its own adjacency cache, and
        # inherits both the shared static slot and the Gram dF just formed at
        # (E_c, x_c), which its first sweep would otherwise recompute verbatim.
        coarse = cache.setdefault("_coarse", {})
        coarse.setdefault("_static", static.setdefault("_coarse", {}))
        coarse["_gram_x"] = (x_c, gram_x_c)
        (wx_c, wz_c), cache["_coarse"] = self.mglayer(
            (x_c, z_c), y_c, E=E_c, sigma=sigma_c, pi=(pi_x, pi_z),
            cache=coarse)

        # prolongate and apply the two coarse-correction steps separately
        # image path stays fixed; latent path follows dF's restriction
        x = x + self.alpha_x(prolong(wx_c - x_c, filter=self.transfer_filter))
        if not self.alpha_z_zero:
            corr_z = wz_c - z_c
            if self.transfer is not None:
                corr_z = self.transfer.prolong(corr_z)
            else:
                corr_z = prolong(corr_z, filter=self.transfer_filter)
            z = z + self.alpha_z(corr_z)

        # post-smooth, inheriting the pre-smoother's cache
        state, cache = self.lpdsB((x, z), y_tilde, E=E, sigma=sigma, pi=pi,
                                  cache=cache)
        return state, cache

    # -- introspection ------------------------------------------------------
    @property
    def depth(self):
        return 1 + (self.mglayer.depth if isinstance(self.mglayer, PDVCycle) else 1)

    @property
    def iters_per_level(self):
        here = [self.lpdsA.J + self.lpdsB.J]
        if isinstance(self.mglayer, PDVCycle):
            return here + self.mglayer.iters_per_level
        return here + [self.mglayer.J]

    def extra_repr(self):
        return (f"depth={self.depth}, iters_per_level={self.iters_per_level}, "
                f"M={self.M} x widen^l (widen={self.widen}), "
                f"coarse_op={self.coarse_op}, fas_dual={self.fas_dual}, "
                f"fas_copies={self.fas_copies}, "
                f"fas_parent_pi={getattr(self, 'fas_parent_pi', False)}, "
                f"alpha_mode={getattr(self, 'alpha_mode', 'free')}, "
                f"alpha_z_zero={self.alpha_z_zero}")


# ===========================================================================
#  MGLPDSNet
# ===========================================================================
class MGLPDSNet(LevelTraceMixin, nn.Module):
    """LPDS whose iterations are primal-dual V-cycles.

    `K` follows the same convention as `MGCDLNet`, so the multigrid ablation is
    a one-key change rather than a different class:

        K = [K_outer, [i0, i1, ...]]   -> K_outer primal-dual V-cycles
        K = int                        -> a plain LPDS stack, no V-cycle

    Returns `(x_hat, (x, z))`. The second element is the repo's usual "latent",
    but for a primal-dual method the state is the PAIR, not the code alone --
    and `models/ladmm.py` threads exactly this back in as `state` when
    `reuse_latent=True`, so handing back `z` only would make the warm start half
    a warm start (`x` would cold-restart from `y~` every ADMM layer).

    PLANAR_STATE (an option, off by default). The iterates `(x, z)` are carried
    between layers as REAL tensors with `[re; im]` stacked on the channel axis,
    instead of complex ones. Every conv then runs planar-in / planar-out with
    no interleaving around it -- the complex path converts the M-channel code
    twice per conv -- and the only complex tensors left are inside the SENSE
    Gram, on the C-channel image. Same parameters, same map (to fp roundoff;
    tests/test_planar_state.py), complex in and complex out at the boundary of
    `forward`, so nothing outside this class can tell. Supported for the local
    prox AND the group prox (`window > 1`: its transforms are real and act on
    each half, and its envelope pairs the halves -- models/prox.py), with
    `widen == 1` and fixed transfers; any other net ignores the flag.
    """

    # Class-level, like `_GaussConvNd.COMPLEX_MODE`. Set for the process from
    # a config's `training.planar_state` by `set_planar_state` (train.py, the
    # eval scripts, the timing tools).
    PLANAR_STATE = False

    def __init__(self, K=(1, (8, 8, 8)), M=169, C=1, P=7, s=2, widen=1,
                 lam0=1e-2, tau0=1e-1, theta0=1e-1, degrees=0, alpha0=1e-1,
                 is_complex=True, window=1, Mh=None, dK=1, sim_fun="distance",
                 nheads=1, rho0=1.0, gamma0=0.8,
                 init_strategy="spectral_norm", subgrad_mode="rigorous",
                 attn_backend="gather", flex_block_size=128,
                 preproc="kspace", resize_noise=False, julia_compat=False,
                 transfer_filter=None, learn_transfer=False,
                 coarse_op="galerkin", fas_dual="legacy", fas_copies="untied",
                 fas_parent_pi=False, alpha_mode="free", alpha_range=None,
                 alpha_z_zero=False, lam_level_scale=1.0, cg_init=False,
                 cg_fact_init=1.0, scale_norm=False, trim_dead=False):
        super().__init__()
        # scale_norm (exp22, 2026-11-05): run the net on y / s with noise level sigma / s,
        # and scale the result back by s. Everything but the thresholds is linear, so this
        # makes the net exactly scale-equivariant, f(c y, c sigma) = c f(y, sigma), whatever
        # s is. Without it a threshold's constant term (lam0) is in absolute data units and
        # means something different on a bright slice than on a dim one; with it thresholds
        # read sigma / s. The statistic (`SCALE_STATS`) decides whether a threshold then
        # means the same on every slice:
        #   "p99"  99th percentile of |E^H y| / mean(E^H E 1): the zero-filled image's
        #          bright-tissue level, the sampled fraction divided out. Tracks the
        #          reference's own 99th percentile to 1.3x (10-90%) on knee R8, against
        #          2.2x for "ram" (scripts/scale_stat_compare.py, 2026-11-05).
        #   "ram"  RAM's mean(|Re y|, |Im y|) over all k-space (models/cg_init.py::
        #          ram_signal_level). Scales with object coverage and with the mask.
        # True means "ram" (the first exp22 configs), False / None is off. Adds no
        # parameter, so lam0 must be given in normalized units. A state handed in, and the
        # (x, z) returned, stay in data units.
        self.scale_norm = _check_scale_norm(scale_norm)
        # cg_init (exp21, 2026-11-03): start from RAM's realigned input, CG-SENSE at
        # deepinv's defaults (models/cg_init.py), instead of E^H y. Layer 0 still
        # spends its sweep forming z from that x, so the layer count is unchanged.
        # cg_fact_init: the learned `fact`'s start (1 is RAM's, trained RAM ends ~23).
        if cg_init and preproc == "image":
            raise ValueError("cg_init needs a measurement operator; preproc='image' "
                             "is denoising, where E = I and the solve returns E^H y")
        self.cg_init = CGInit(fact_init=cg_fact_init) if cg_init else None
        K_outer, iters = _parse_K(K)
        # The coarse-correction steps (ALPHA_MODES); "free" -- what every net
        # before 2026-10-26 trained with -- stays the default so old configs,
        # which lack the key, build the same net.
        self.alpha_mode, self.alpha_range = _check_alpha_mode(alpha_mode, alpha_range, widen)
        self.alpha_z_zero = _check_alpha_z_zero(alpha_z_zero, widen)
        # How the coarse levels apply the DUAL FAS correction (see FAS_DUAL),
        # which operators the corrections are formed with (FAS_COPIES), and
        # whether a nested level restricts its residual net of its own pi
        # (`_check_fas_parent_pi`). "legacy" / "untied" / False is what every
        # net before 2026-10-22 trained with; False stays the default so their
        # configs, which lack the key, keep building that net.
        self.fas_dual = _check_fas_dual(fas_dual)
        self.fas_copies = _check_fas_copies(fas_copies)
        self.fas_parent_pi = _check_fas_parent_pi(fas_parent_pi)
        # The coarse levels' forward model -- "galerkin" (E . P: exact, but
        # every coarse Gram runs the full-resolution multicoil FFTs) or
        # "rediscretize" (SENSE posed on the coarse grid; see
        # operators/coarse.py and tests/test_coarse_operator.py). Changes no
        # parameter, so either can load the other's checkpoint.
        if coarse_op not in COARSE_OPS:
            raise ValueError(f"coarse_op must be one of {COARSE_OPS}, got {coarse_op!r}")
        self.coarse_op = coarse_op
        self.K, self.iters = K_outer, iters
        self.M, self.C, self.P, self.s = int(M), int(C), int(P), int(s)
        self.preproc, self.resize_noise = preproc, bool(resize_noise)
        self.is_complex, self.window, self.widen = bool(is_complex), int(window), int(widen)
        self.transfer_filter = _check_filter(transfer_filter)
        self.learn_transfer = bool(learn_transfer)
        self.levels = 1 if iters is None else len(iters)
        self.attn_backend = attn_backend
        if preproc not in ("image", "kspace", "identity"):
            raise ValueError(
                f"preproc must be 'image' (denoising), 'kspace' "
                f"(reconstruction) or 'identity'; got {preproc!r}")

        # Every level halves, on the image grid and the strided latent grid.
        self.pad_stride = self.s * (2 ** (self.levels - 1))

        prox_kws = dict(tau0=lam0, degrees=degrees, nheads=nheads, dK=dK,
                        sim_fun=sim_fun, rho0=rho0, gamma0=gamma0,
                        init_strategy=init_strategy, subgrad_mode=subgrad_mode,
                        attn_backend=attn_backend, flex_block_size=flex_block_size)
        layer_kws = dict(P=P, stride=s, is_complex=is_complex, window=window,
                         Mh=Mh, lam0=lam0, tau0=tau0, theta0=theta0,
                         degrees=degrees, prox_kws=prox_kws)

        if iters is None:                                   # plain LPDS
            self.net = LPDSStack(K_outer, lambda: make_lpds_layer(
                C, M, **layer_kws))
        else:
            self.net = _OuterStack(K_outer, lambda: PDVCycle(
                iters, C, M, widen=widen, alpha0=alpha0,
                julia_compat=julia_compat,
                transfer_filter=self.transfer_filter,
                learn_transfer=self.learn_transfer, coarse_op=coarse_op,
                fas_dual=fas_dual, fas_copies=fas_copies,
                fas_parent_pi=fas_parent_pi, alpha_mode=alpha_mode,
                alpha_range=alpha_range, alpha_z_zero=alpha_z_zero,
                lam_level_scale=lam_level_scale, **layer_kws))
            if fas_dual == "gradient":
                _check_gradient_fas_proxes(self)
        # trim_dead (2026-12-11), plain LPDS only: the last sweep is its primal step alone and the
        # parameters that can never train (its dual step; layer 0's primal step, a cold start)
        # become buffers -- models/lpds.py::trim_dead_lpds_layers_. Same output and checkpoint keys.
        self.trim_dead = bool(trim_dead)
        if self.trim_dead:
            if iters is not None:
                raise NotImplementedError("trim_dead covers the plain LPDS stack, not V-cycles")
            trim_dead_lpds_layers_(self, "net.layers", self.net.layers, cold_start=True)

    # ----------------------------------------------------------------------
    def forward(self, y, E=None, sigma=None, state=None):
        if state is not None and state[1] is not None and getattr(self, "trim_dead", False):
            raise ValueError("a warm start runs layer 0 as a full sweep, whose primal step "
                             "trim_dead froze (the cold start never trains it): build the net "
                             "with trim_dead=False to warm-start it")
        if E is None:
            E = Identity()
        if not self.scale_norm:
            return self._forward(y, E, sigma, state)
        s = scale_statistic(y, E, self.scale_norm).clamp_min(1e-12).to(y.real.dtype)  # (B,)
        sb = s.view(-1, 1, 1, 1)
        # The levels a trace records live in normalized units; level_images rescales them.
        self.last_scale = sb.detach()
        if state is not None:
            state = tuple(None if t is None else t / sb for t in state)
        x_hat, (x, z) = self._forward(y / s.view(-1, *([1] * (y.dim() - 1))), E,
                                      _scale_sigma(sigma, s), state)
        return x_hat * sb, (x * sb, z * sb)

    def _forward(self, y, E, sigma, state):

        # SEAM for a future SensitivityNet: estimate the maps from the ACS of
        # `y` here and `set_sensitivity_map(E, smaps)` before preprocessing.
        # `mg_lpds.jl` does exactly that when `use_smaps=false`.

        # The start is solved on the operator as given, before preprocessing pads
        # it; a warm start handed in (`state`, e.g. LADMM's reuse_latent) wins.
        x0 = (self.cg_init(y, E, sigma)
              if self.cg_init is not None and state is None and not isinstance(E, Identity)
              else None)

        if self.preproc == "kspace":
            y_tilde, E, params = kspace_pre_process(y, E, self.pad_stride)
            post = kspace_post_process
            if x0 is not None:
                mu, pad = params
                x0 = (_pad_complex(x0, pad) if any(pad) else x0) - mu
        else:
            x_adj = E.adjoint(y) if not isinstance(E, Identity) else y
            if self.preproc == "identity":
                y_tilde, params, post = x_adj, None, None
                self._check_grid(x_adj.shape[-2:])
            else:
                y_tilde, params = pre_process(x_adj, self.pad_stride)
                post = lambda x, p: post_process(x, list(p))    # noqa: E731

        if x0 is not None:
            state = (x0, None)

        planar = self.planar_state_active() and torch.is_complex(y_tilde)
        if planar:
            y_tilde = to_planar(y_tilde)
            if state is not None:
                state = tuple(None if s is None else to_planar(s) for s in state)

        (x, z), _ = self.net(state, y_tilde, E=E, sigma=sigma, cache={})
        if planar:
            x, z = to_complex(x), to_complex(z)
        x_hat = x if params is None else post(x, params)
        return x_hat, (x, z)

    def planar_state_active(self):
        """Is the planar state both requested and expressible for this net?"""
        return bool(self.PLANAR_STATE and getattr(self, "is_complex", False)
                    and getattr(self, "widen", 1) == 1
                    and not self.learn_transfer
                    and self._planar_proxes())

    def _planar_proxes(self):
        """Does every prox slot hold a prox that takes a planar code? Exactly
        `SoftThreshold` or `GroupThreshold` -- not a subclass, whose own
        `forward` (a guided prox, say) knows nothing about the planar form."""
        ok = getattr(self, "_planar_proxes_ok", None)
        if ok is None:
            slots = [m for m in self.modules() if isinstance(m, FenchelProx)]
            ok = bool(slots) and all(type(m.prox) in (SoftThreshold, GroupThreshold)
                                     for m in slots)
            self._planar_proxes_ok = ok
        return ok

    def _check_grid(self, hw):
        H, W = int(hw[0]), int(hw[1])
        if H % self.pad_stride or W % self.pad_stride:
            raise ValueError(
                f"{type(self).__name__} got a {H}x{W} input, not a multiple of "
                f"pad_stride={self.pad_stride} (= s={self.s} x "
                f"2^(levels-1={self.levels - 1})). With preproc='identity' "
                f"nothing pads it, so the V-cycle's restrict/prolong round trip "
                f"would not land back on the input grid.")

    # ----------------------------------------------------------------------
    def compile_flex(self):
        """torch.compile every group prox's fused kernel (GPU; call once).

        `train.py` calls this whenever `attn_backend == "flex"`. Without it a
        group-prox MGLPDSNet raises AttributeError there -- the flag was
        already threaded through the constructor, but the hook was missing.
        """
        for m in self.modules():
            if isinstance(m, GroupThreshold) and m.attn_backend == "flex":
                m.compile_flex()
        return self

    @torch.no_grad()
    def project(self):
        """Constraint projection, each constrained module ONCE.

        Top-down: a module that defines `project_` is called and NOT descended
        into -- it owns its subtree (`LPDSLayer` projects its convs, steps and
        prox; a prox projects its thresholds; `PDObjectiveDownsample` its convs
        and proxes). Walking `self.modules()` instead called every owner AND
        every child the owner had just projected: 744 threshold clamps for 276
        `Polynomial`s in the [6,[4,4,6]] V-cycle, every training step. Clamps
        are idempotent, so the result is identical (tests/test_mg_project.py).

        The contract this puts on a new module: if it defines `project_`, that
        method must reach every constrained module beneath it.
        """
        seen = set()

        def walk(mod):
            for child in mod.children():
                if id(child) in seen:          # a module shared by two parents
                    continue
                seen.add(id(child))
                if hasattr(child, "project_"):
                    child.project_()
                else:
                    walk(child)

        # The convs' unit-ball projections are collected and applied together
        # (models/base.py): one stacked norm instead of ~10 kernels per conv.
        with batched_projection():
            walk(self)

    def vcycles(self):
        """`[(outer, level, PDVCycle)]` in construction order; level 0 finest.
        A V-cycle at `level` owns the correction L(level+1) -> L(level)."""
        out = []
        for k, V in enumerate(getattr(self.net, "layers", [])):
            level = 0
            while isinstance(V, PDVCycle):
                out.append((k, level, V))
                V, level = V.mglayer, level + 1
        return out

    def param_logs(self):
        """Derived series for `visualization/params.py::get_param_logs` (logged
        under `params/`): alpha_z's mean / min / max over its channels, per
        V-cycle and correction. alpha_z has M elements, above get_param_logs'
        64-element cutoff, so without this its values never reach wandb --
        only its grad_norm does. alpha_x (one element) is logged as is. A
        "fixed" step is constant 1 and is left out. Three numbers per
        correction, one host transfer for all of them."""
        names, stats = [], []
        for k, level, V in self.vcycles():
            a = V.alpha_z
            if getattr(a, "mode", "free") in ("fixed", "zero"):
                continue
            w = a.weight.detach().float().reshape(-1)
            key = f"alpha_z/V{k + 1}_L{level + 1}toL{level}"
            names += [f"{key}.mean", f"{key}.min", f"{key}.max"]
            stats += [w.mean(), w.min(), w.max()]
        if not stats:
            return {}
        return dict(zip(names, torch.stack(stats).tolist()))

    def load_state_dict(self, state_dict, strict=True, **kw):
        """`nn.Module.load_state_dict`, refusing a checkpoint that would split a
        SHARED module. Under `fas_copies="tied"` the downsampler's modules are
        F_1's / C_1's, so each of their tensors has two keys; an "untied"
        checkpoint carries different values under them, and loading it would
        silently overwrite the layers' weights with the copies'."""
        groups = {}
        for k, v in self.state_dict(keep_vars=True).items():
            groups.setdefault(id(v), []).append(k)
        for keys in groups.values():
            present = [k for k in keys if k in state_dict]
            for k in present[1:]:
                a, b = state_dict[present[0]], state_dict[k]
                if a.shape != b.shape or not torch.equal(a, b.to(a.device)):
                    raise ValueError(
                        f"checkpoint has different values under {present[0]!r} and {k!r}, "
                        f"which are ONE tensor in this net (fas_copies={self.fas_copies!r}): "
                        f"it was trained with untied FAS copies -- build the net with "
                        f"fas_copies='untied' to load it")
        return super().load_state_dict(state_dict, strict=strict, **kw)

    def extra_repr(self):
        return (f"K={self.K}, iters={self.iters}, M={self.M}, s={self.s}, "
                f"coarse_op={self.coarse_op}, fas_dual={self.fas_dual}, "
                f"fas_copies={self.fas_copies}, "
                f"fas_parent_pi={getattr(self, 'fas_parent_pi', False)}, "
                f"alpha_mode={getattr(self, 'alpha_mode', 'free')}, "
                f"alpha_z_zero={self.alpha_z_zero}")


PLANAR_STATE_ENV = "IMMAP_PLANAR_STATE"


def planar_state_override():
    """The `IMMAP_PLANAR_STATE` environment override: True / False, or None
    when it is unset. Only "1" and "0" are accepted -- a typo must not read as
    one of them."""
    v = os.environ.get(PLANAR_STATE_ENV, "").strip()
    if not v:
        return None
    if v not in ("0", "1"):
        raise ValueError(f"{PLANAR_STATE_ENV} must be 1 or 0, got {v!r}")
    return v == "1"


def set_planar_state(flag=None):
    """Set `MGLPDSNet.PLANAR_STATE` for the process -> the value now in force.

    `flag` is a config's `training.planar_state`; None (the key is absent)
    leaves the class default, so existing configs are unchanged. The
    environment variable `IMMAP_PLANAR_STATE=1|0` overrides the config: it is
    how a run whose config predates the key -- a resumed training run, a
    trained net being evaluated or dumped -- gets the planar state without its
    saved config being edited.

    Like `set_complex_mode`, this changes no parameter and (to fp roundoff) no
    output or gradient, so a checkpoint trained under either state loads and
    continues under the other. Nets the planar state is not implemented for
    ignore it (`MGLPDSNet.planar_state_active`).
    """
    env = planar_state_override()
    if env is not None:
        flag = env
    if flag is not None:
        if not isinstance(flag, bool):
            raise ValueError(f"training.planar_state must be true or false, got {flag!r}")
        MGLPDSNet.PLANAR_STATE = flag
    return MGLPDSNet.PLANAR_STATE


def planar_state_report(model):
    """One line for a log: is the planar state on, and does `model` use it?"""
    from models.guide_split import GuideSplitNet    # the guided nets carry it too
    from models.guided_lpds import LGGSNet
    nets = [m for m in model.modules()
            if isinstance(m, (MGLPDSNet, LGGSNet, GuideSplitNet))]
    if not MGLPDSNet.PLANAR_STATE:
        return "planar state: off"
    if nets and all(m.planar_state_active() for m in nets):
        return "planar state: ON (iterates carried as real [re; im] tensors)"
    why = ("this model has no MGLPDSNet, LGGSNet or GuideSplitNet" if not nets else
           "not implemented for widen > 1, learned transfers, a guided prox inside "
           "MGLPDSNet, or a real-valued net")
    return f"planar state: requested but NOT in use -- {why}"


class _OuterStack(nn.Module):
    """K untied V-cycles, threading `(x, z)` between them."""

    def __init__(self, K, factory):
        super().__init__()
        self.K = int(K)
        proto = factory()
        self.layers = nn.ModuleList([proto] + [copy.deepcopy(proto)
                                               for _ in range(self.K - 1)])

    @property
    def first(self):
        return self.layers[0]

    def forward(self, state, y_tilde, E=None, sigma=None, pi=None, cache=None):
        if cache is None:
            cache = {}
        # One static slot for the whole stack: every outer V-cycle coarsens the
        # same (y~, E, sigma), so the restrictions are built once per pass.
        static = cache.setdefault("_static", {})
        for k, layer in enumerate(self.layers):
            # `cache` was previously rebound to the layer's own sub-dict, so
            # `_outer1` was created inside `_outer0` rather than beside it. The
            # sub-dicts start empty either way, so nothing read the difference,
            # but the shared static slot below needs them to be siblings.
            sub = cache.setdefault(f"_outer{k}", {})
            sub.setdefault("_static", static)
            state, cache[f"_outer{k}"] = layer(
                state, y_tilde, E=E, sigma=sigma, pi=pi, cache=sub)
        return state, cache

    def extra_repr(self):
        return f"K={self.K}"


def _parse_K(K):
    """`[K_outer, [i0, i1, ...]]` -> multigrid; a bare int -> plain LPDS."""
    if isinstance(K, int) or (torch.is_tensor(K) and K.dim() == 0):
        return int(K), None
    K = list(K)
    assert len(K) == 2, "K must be [K_outer, iters_per_level] or an int"
    K_outer, iters = int(K[0]), list(K[1])
    assert len(iters) >= 1
    if len(iters) == 1:                       # degenerate: no coarse level
        return K_outer * iters[0], None
    return K_outer, iters
