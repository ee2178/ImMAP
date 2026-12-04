import torch
import torch.fft as fft
import torch.nn.functional as F
import math
from typing import Tuple
from operators.base import Operator

### General MRI Utilities

def fftc(x, dim = (-2, -1), mode = 'ortho', real = False):
    # If our input is real, use rfft and irfft
    if real is True:
        return fft.fftshift(fft.rfftn(fft.ifftshift(x, dim = dim), dim = dim, norm = mode), dim = dim)
    else:
        return fft.fftshift(fft.fftn(fft.ifftshift(x, dim = dim), dim = dim, norm = mode), dim = dim)

def ifftc(x, dim = (-2, -1), mode = 'ortho', real = False):
    if real is True:
        return fft.fftshift(fft.irfftn(fft.ifftshift(x, dim = dim), dim = dim, norm = mode), dim = dim)
    else:
        return fft.fftshift(fft.ifftn(fft.ifftshift(x, dim = dim), dim = dim, norm = mode), dim = dim)

def mri_encoding(x, mask, smaps):
    # x         B x 1 x H x W
    # smaps     B x C x H x W
    # mask      B x 1 x H x W
    x_coils = smaps * x         # B x C x H x W
    y_coils = fftc(x_coils)     # B x C x H x W
    y_mask = y_coils * mask     # B x C x H x W
    return y_mask

def mri_decoding(y, mask, smaps):
    # y         B x C x H x W
    # smaps     B x C x H x W
    # mask      B x 1 x H x W
    y_mask = mask * y           # B x C x H x W
    x_coils = ifftc(y_mask)     # B x C x H x W
    x = torch.sum(smaps.conj()*x_coils, dim = 1, keepdim = True) # B x 1 x H x W
    return x

# NOTE: `mri_awgn` lives in operators/noise.py. A stale 4-argument copy used to
# sit here; it never applied the sensitivity maps and referenced an undefined
# name, and having two functions of the same name in sibling modules made the
# wrong one easy to import.

### Creating Operator Classes for Fourier and MRI Ops

class FFT2D(Operator):
    # Use our operator class and existing fftc functions to define a fourier operator class with a proper adjoint
    OP_KIND = "centered_fft"

    def forward(self, x):
        return fftc(x)

    def adjoint(self, x):
        return ifftc(x)

    # -- fused SENSE Gram ---------------------------------------------------
    def sense_gram(self, x, smaps, mask):
        """`E^H E x` for `E = Mask(m) @ FFT2D() @ Sense(s)`, without the shifts.

        Writing `A = fftshift` and `B = ifftshift`, so `fftc = A F B` and
        `ifftc = A F^-1 B`, the Gram expands to

            sum_c conj(s) . A F^-1 B [ conj(m) . m . A F B (s.x) ]

        `B` and `A` are mutually inverse circular rolls, so `B(q . A F B u)`
        is `B(q) . F(B u)` and the inner pair collapses.  What is left is
        `A G(B u)` with `G = F^-1 diag(B(|m|^2)) F` -- a circular convolution,
        which commutes with the roll `B`, so `A G B = G`.  Every shift cancels:

            E^H E x = sum_c conj(s) . F^-1 [ ifftshift(|m|^2) . F (s . x) ]

        That drops four `fftshift`s over a (B, coils, H, W) complex tensor and
        one of the two mask multiplies.  Exact, not an approximation: for a 0/1
        mask it agrees with the generic path bitwise, and the roll-commutation
        argument needs no parity assumption on H or W.

        LINE MASKS: 1-D FFTs (DualCDL's `ops.SenseOp`; notes/dualcdl_borrowables.md).
        When `|m|^2` is constant along one axis -- fastMRI's phase-encode lines are
        columns, constant along the readout H -- the weight is too, and the 2-D
        transforms split as F = F_H F_W with F_H^-1 F_H = I on that axis:

            E^H E x = sum_c conj(s) . F_W^-1 [ ifftshift_W(|m|^2) . F_W (s . x) ]

        Half the FFT work (the length-H transforms are gone) and the same map to
        float rounding (tests/test_fast_gram.py).  Any other mask (SSDU's points,
        a 2-D Poisson mask) keeps the 2-D form.
        """
        w, dim = self._gram_weight(mask)
        if dim is None:
            U = fft.fftn(smaps * x, dim=(-2, -1), norm="ortho")
            v = fft.ifftn(U * w, dim=(-2, -1), norm="ortho")
        else:
            U = fft.fft(smaps * x, dim=dim, norm="ortho")
            v = fft.ifft(U * w, dim=dim, norm="ortho")
        return torch.sum(torch.conj(smaps) * v, dim=1, keepdim=True)

    @staticmethod
    def _line_axis(mask, m2):
        """The axis (-1 or -2) to transform along when `m2` = |mask|^2 is constant along the
        other one, else None.

        NO HOST SYNC IN THE STEP. Training builds a new E (and FFT2D) every step but gets the
        SAME mask tensor back from physics.mask.get_mask_cached, so the answer is memoised on
        the mask tensor itself (masks are never written in place: the cache hands them out).
        A mask stored broadcast (size 1, or stride 0 from `expand`, on an axis) needs no look at
        its values; any other is compared once -- one sync, the first time that tensor is seen.
        (A sync per step cost lggs_dualcdl's forward ~20 ms of CPU run-ahead.)"""
        cached = getattr(mask, "_immap_line_axis", "unset")
        if cached != "unset":
            return cached
        dim = None
        if m2.dim() >= 2:
            H, W = m2.shape[-2], m2.shape[-1]
            sh, sw = mask.stride(-2), mask.stride(-1)
            if (H == 1 or sh == 0) and W > 1:
                dim = -1
            elif (W == 1 or sw == 0) and H > 1:
                dim = -2
            elif H > 1 and bool((m2 == m2[..., :1, :]).all()):
                dim = -1
            elif W > 1 and bool((m2 == m2[..., :, :1]).all()):
                dim = -2
        try:
            mask._immap_line_axis = dim
        except (AttributeError, RuntimeError):
            pass
        return dim

    def _gram_weight(self, mask):
        """(weight, axis): `ifftshift(|mask|^2)` and the axis of the 1-D form (None: 2-D),
        memoised against the mask's identity.

        For a line mask the weight is the 1-D one, `ifftshift` along that axis of
        one line of `|mask|^2` (size 1 on the other axis, broadcast).

        One `E` serves every level of a V-cycle (`galerkin` reuses the same
        sub-operators), so this is built once per forward pass rather than once
        per Gram.  A mask that requires grad is never cached -- the accessors
        in `operators/accessors.py` build a fresh `Mask` whenever the maps or
        the mask change, so a stale hit is impossible, but keeping an autograd
        node alive across calls is not worth the saving.
        """
        cached = getattr(self, "_gram_weight_cache", None)
        if cached is not None and cached[0] is mask:
            return cached[1]
        m2 = mask.abs() ** 2
        dim = self._line_axis(mask, m2) if torch.is_tensor(m2) and m2.dim() >= 2 else None
        if dim == -1:
            w = fft.ifftshift(m2[..., :1, :], dim=-1)
        elif dim == -2:
            w = fft.ifftshift(m2[..., :, :1], dim=-2)
        else:
            w = fft.ifftshift(m2, dim=(-2, -1))
        out = (w, dim)
        if not mask.requires_grad:
            self._gram_weight_cache = (mask, out)
        return out


