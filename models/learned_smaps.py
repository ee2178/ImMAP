"""
LEARNED COIL MAPS (2026-12-07): a sensitivity network that estimates complex coil maps from a
scan's own undersampled k-space, trained end-to-end through the reconstruction loss -- TGVN's /
fastMRI's SensitivityModel with Sljiva's phase reference.

    coil images   c = F^-1 k_in                              (B, C, H, W)
    per coil      s~_c = NormUnet(c_c)                       each coil alone, as a (re, im) image
    unit RSS      s_c = s~_c / sqrt(sum_c' |s~_c'|^2 + eps)
    phase         s_c <- s_c sgn(sum_c' conj(s_c') c_acs,c')  (phase_ref "acs")

`source` picks k_in:
  "kspace"  the whole undersampled k-space, as TGVN's vendored SensitivityModel takes it
            (models/tgvn/_upstream.py: no ACS cut). The aliased high frequencies are what let it
            follow a sharp coil-profile change (the knee's bright markers) that 15-line ACS
            estimators (online ESPIRiT k4) smooth over.
  "acs"     the centre lines only, Hamming-windowed -- Sljiva's SensitivityNet
            (src/networks/e2e_varnet.jl: center_mask .* hamming_window(k) .* k), and fastMRI's
            E2E-VarNet's ACS cut.

PHASE. Coil maps are defined up to a per-pixel phase shared by the coils; a U-Net's output has
no convention at all, which is why TGVN without supplied maps returns a magnitude. phase_ref
"acs" is Sljiva's `phase_correct`, referenced to the scan's own low-resolution ACS image: the maps
are rotated so that image's coil combination S^H c_acs is real and non-negative, i.e. the
reconstruction carries the object's phase MINUS its smooth low-resolution phase. Two scans
(target and guide) phase-corrected this way share one convention -- both images ~real at low
resolution -- which is what a net coupling their complex images needs. The phase field is taken
under no_grad: it is a gauge choice, and its derivative (~1 / |S^H c_acs|) is unbounded in the
background. phase_ref None leaves the U-Net's phase.

The maps are complex and unit-RSS everywhere (no support mask), as the upstream estimator's.
"""

import torch
import torch.nn as nn

from operators.fourier import ifftc
from physics.online_smaps import acs_line_count, center_mask, hamming_window

SOURCES = ("kspace", "acs")
PHASE_REFS = ("acs", None)


def sampled_columns(k):
    """(B, W) bool: the phase-encode columns `k` (B, C, H, W) samples (any nonzero entry)."""
    return k.abs().sum(dim=1).sum(dim=-2) > 0


class LearnedSmaps(nn.Module):
    """k (B, C, H, W) complex, zero-filled -> complex unit-RSS maps (B, C, H, W). Module doc."""

    def __init__(self, chans=8, pools=4, source="kspace", phase_ref="acs", eps=1e-8):
        super().__init__()
        if source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}, got {source!r}")
        if phase_ref not in PHASE_REFS:
            raise ValueError(f"phase_ref must be one of {PHASE_REFS}, got {phase_ref!r}")
        # the guarded whitening TGVN runs its NormUnets with (a ridge before the Cholesky)
        from models.tgvn.adapter import _StableNormUnet
        self.unet = _StableNormUnet(int(chans), int(pools))
        self.source, self.phase_ref, self.eps = source, phase_ref, float(eps)

    def acs(self, k, acs_lines=None):
        """k with only its contiguous centre lines kept (the ACS) -- at most `acs_lines` of them
        when given (a fully-sampled scan's "ACS" is otherwise all of k-space)."""
        cols = sampled_columns(k)
        lines = acs_line_count(cols)
        if acs_lines is not None:
            lines = min(lines, int(acs_lines))
        if lines <= 0:
            raise ValueError("LearnedSmaps: the k-space samples no centre line (no ACS)")
        return k * center_mask(cols, lines).to(k.dtype)

    def forward(self, k, acs_lines=None):
        """`acs_lines`: cap on the ACS (input and phase reference); None = the contiguous centre
        run. A guided net passes the target's count for a fully-sampled guide, so both scans are
        phase-referenced at the same resolution."""
        k_acs = (self.acs(k, acs_lines) if (self.source == "acs" or self.phase_ref == "acs")
                 else None)
        k_in = k if self.source == "kspace" else hamming_window(k_acs)
        c = ifftc(k_in)
        B, C, H, W = c.shape
        x = torch.view_as_real(c.reshape(B * C, 1, H, W).to(torch.complex64).contiguous())
        s = self.unet(x)                                             # (B C, 1, H, W, 2)
        s = torch.view_as_complex(s.float().contiguous()).reshape(B, C, H, W)
        s = s * torch.rsqrt(s.abs().pow(2).sum(dim=1, keepdim=True) + self.eps)
        if self.phase_ref == "acs":
            with torch.no_grad():
                t = (s.conj() * ifftc(k_acs)).sum(dim=1, keepdim=True)
                a = t.abs()
                pf = torch.where(a > 0, t / a.clamp_min(1e-30), torch.ones_like(t))
            s = s * pf
        return s

    def extra_repr(self):
        return f"source={self.source}, phase_ref={self.phase_ref}"
