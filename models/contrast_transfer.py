"""
ContrastTransfer -- a deliberately TINY net that maps the guide contrast onto the target's, so a
same-contrast guided network (LGGS) can use a different-contrast guide.

LGGS pools pixels by their similarity in the GUIDE (models/guided_prox.py): it assumes the guide
looks like the target. A PD guide for a PDFS target breaks that where the contrasts disagree --
fat is bright in PD and suppressed in PDFS -- so pixels that are alike in PD get pooled although
they differ in PDFS. This net is pretrained on its own (training/contrast_transfer.py: guide in,
fully-sampled target out) and then frozen inside LGGS (LGGSNet(guide_transfer=...)), which sees
T(guide) instead of the guide.

Input: the guide exactly as a guided recon net gets it -- the side scan coil-combined under the
operator's maps (training/recon.py::_guide), complex (B, 1, H, W) or (B, G, 1, H, W).

    arch "pixel"   per-pixel MLP (1x1 convs): a pure intensity map, no spatial context
         "patch"   one kernel x kernel conv, then 1x1 layers: an MLP on a small neighbourhood
         "unet"    a very small UNet (`levels` resolutions, `width` channels at the top)
    mode "mag"     magnitude in, magnitude out, the GUIDE's phase kept:
                       T(g) = relu(|g| + f(|g|)) * g / |g|
                   LGGS's similarity is phase-invariant (pidistance), so the magnitude is what
                   matters; the residual form starts the net at the identity
         "complex" [Re, Im] in and out, T(g) = g + f(g): also learns a phase map

Every arch is residual around the identity (f's last layer starts at zero), so an untrained
transfer IS the plain guide.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

ARCHS = ("pixel", "patch", "unet")
MODES = ("mag", "complex")


def _mlp(c_in, c_out, width, depth, kernel):
    """`depth` conv layers; the first `kernel` x `kernel`, the rest 1x1, ReLU between."""
    layers, c = [], c_in
    for i in range(depth - 1):
        k = kernel if i == 0 else 1
        layers += [nn.Conv2d(c, width, k, padding=k // 2, padding_mode="reflect"), nn.ReLU()]
        c = width
    k = kernel if depth == 1 else 1
    layers.append(nn.Conv2d(c, c_out, k, padding=k // 2, padding_mode="reflect"))
    return nn.Sequential(*layers)


class _TinyUNet(nn.Module):
    def __init__(self, c_in, c_out, width=8, levels=2):
        super().__init__()
        if levels < 1:
            raise ValueError(f"levels must be >= 1, got {levels}")
        self.levels = int(levels)

        def block(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, padding_mode="reflect"),
                                 nn.ReLU(),
                                 nn.Conv2d(b, b, 3, padding=1, padding_mode="reflect"),
                                 nn.ReLU())
        ws = [int(width) * 2 ** i for i in range(self.levels)]
        self.down = nn.ModuleList([block(c_in if i == 0 else ws[i - 1], ws[i])
                                   for i in range(self.levels)])
        self.up = nn.ModuleList([block(ws[i] + ws[i + 1], ws[i])
                                 for i in range(self.levels - 1)])
        self.head = nn.Conv2d(ws[0], c_out, 1)

    def forward(self, x):
        H, W = x.shape[-2:]
        m = 2 ** (self.levels - 1)
        ph, pw = (-H) % m, (-W) % m
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        skips = []
        for i, d in enumerate(self.down):
            x = d(x if i == 0 else F.avg_pool2d(x, 2))
            skips.append(x)
        for i in reversed(range(self.levels - 1)):
            x = F.interpolate(x, size=skips[i].shape[-2:], mode="bilinear", align_corners=False)
            x = self.up[i](torch.cat([skips[i], x], dim=1))
        return self.head(x)[..., :H, :W]


class ContrastTransfer(nn.Module):
    # what training/i2sb_recon.py::_measure / training/recon.py::_guide read off a net: it takes
    # the image-domain guide, on the measured grid, combined with the operator's maps
    guided = True
    guide_domain = "image"
    pad_stride = 1
    uses_operator_smaps = True

    def __init__(self, arch="unet", mode="mag", width=8, depth=3, kernel=3, levels=2):
        super().__init__()
        if arch not in ARCHS:
            raise ValueError(f"arch {arch!r} not in {ARCHS}")
        if mode not in MODES:
            raise ValueError(f"mode {mode!r} not in {MODES}")
        self.arch, self.mode = arch, mode
        c = 1 if mode == "mag" else 2
        if arch == "pixel":
            self.f = _mlp(c, c, int(width), int(depth), 1)
        elif arch == "patch":
            self.f = _mlp(c, c, int(width), int(depth), int(kernel))
        else:
            self.f = _TinyUNet(c, c, int(width), int(levels))
        last = [m for m in self.f.modules() if isinstance(m, nn.Conv2d)][-1]
        nn.init.zeros_(last.weight)                 # starts at the identity
        nn.init.zeros_(last.bias)

    def forward(self, guide):
        if not torch.is_complex(guide):
            raise TypeError(f"ContrastTransfer takes the complex guide image, got {guide.dtype}")
        shape = guide.shape
        g = guide.reshape(-1, 1, *shape[-2:])        # (B[, G], 1, H, W) -> (N, 1, H, W)
        if self.mode == "mag":
            mag = g.abs()
            m = F.relu(mag + self.f(mag))
            phase = torch.where(mag > 0, g / mag.clamp_min(1e-12), torch.ones_like(g))
            out = m * phase
        else:
            p = torch.cat([g.real, g.imag], dim=1)
            d = self.f(p)
            out = g + torch.complex(d[:, :1], d[:, 1:2])
        return out.reshape(shape)

    def extra_repr(self):
        n = sum(p.numel() for p in self.parameters())
        return f"arch={self.arch}, mode={self.mode}, params={n}"


# ---- measurement-calibrated transfer (2026-12-02) ----------------------------------------------
# The nets above see the guide ALONE, so they can only learn the average PD -> PDFS map. How well
# fat is suppressed varies per scan and per region (B0, coil shading), and the measurement holds
# the target's own contrast at low resolution: the ACS block is fully sampled. So:
#
#     x_acs = E^H (c * y)          the target through the ACS band only (c: the centre columns)
#     w_acs = E^H (c * E w)        the guide through the SAME band, so the two compare like for like
#
# and the transfer is calibrated per slice from (w_acs, x_acs), with the guide's full-resolution
# structure carried by w (scripts/acs_transfer.py: the no-training baselines and the training).

def acs_images(y, E, guide, lines):
    """(x_acs, w_acs) on E's image grid: the measurement and the guide through the `lines`
    centre phase-encode columns of k-space (the ACS, inside every mask). guide (B, 1, H, W)."""
    from physics.online_smaps import center_mask
    c = center_mask(y, int(lines))
    return E.adjoint(y * c), E.adjoint(E.forward(guide) * c)


def gauss_blur(x, sigma):
    """Separable Gaussian blur (std `sigma` px, reflect-padded) of a real or complex (N, C, H, W)."""
    if torch.is_complex(x):
        return torch.complex(gauss_blur(x.real, sigma), gauss_blur(x.imag, sigma))
    r = int(math.ceil(3 * float(sigma)))
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (t / float(sigma)) ** 2)
    k = k / k.sum()
    N, C, H, W = x.shape
    z = x.reshape(N * C, 1, H, W)
    z = F.conv2d(F.pad(z, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    z = F.conv2d(F.pad(z, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))
    return z.reshape(N, C, H, W)


def _ms(x):
    """Per-sample mean |x|^2 over (C, H, W), shaped to broadcast."""
    return x.abs().pow(2).mean(dim=(-3, -2, -1), keepdim=True)


def slice_stats(x_acs, w_acs, mask=None):
    """The per-slice scales the transfer nets normalize by, {"rx", "rw", "c"} each (N, 1, 1, 1):
    rx = rms(x_acs), rw = rms(w_acs), c the complex least-squares gain of w_acs onto x_acs -- over
    the `mask` pixels (the anatomy; 2026-12-03), else (mask None, or a sample's mask empty) over the
    whole image. In-mask statistics do not depend on how much background is in view, so a training
    crop can carry its FULL slice's numbers and normalize exactly as the full slice does at test."""
    xa, wa = (t.reshape(-1, 1, *t.shape[-2:]) for t in (x_acs, w_acs))
    dims = (-3, -2, -1)
    if mask is None:
        m = torch.ones_like(xa.real)
    else:
        m = mask.reshape(xa.shape).to(xa.real.dtype)
        m = torch.where(m.sum(dims, keepdim=True) > 0, m, torch.ones_like(m))
    n = m.sum(dims, keepdim=True)
    ew = (wa.abs().pow(2) * m).sum(dims, keepdim=True)
    return dict(rx=((xa.abs().pow(2) * m).sum(dims, keepdim=True) / n).sqrt().clamp_min(1e-12),
                rw=(ew / n).sqrt().clamp_min(1e-12),
                c=(xa * wa.conj() * m).sum(dims, keepdim=True) / ew.clamp_min(1e-30))


STAT_KEYS = ("rx", "rw", "c")
NORMS = ("image", "mask")


def local_gain(w_acs, x_acs, sigma, eps=0.01, ref=None):
    """The complex least-squares gain a(r) with x_acs ~ a w_acs over a Gaussian window (std sigma):
    a = G(x_acs conj w_acs) / (G|w_acs|^2 + eps ref), ref = mean|w_acs|^2 over the input unless
    given (the nets pass rw^2 of slice_stats). x_syn = a w is the RATIO-IMAGE transfer: the
    target's contrast (and smooth phase) at low resolution, the guide's detail."""
    num = gauss_blur(x_acs * w_acs.conj(), sigma)
    den = gauss_blur(w_acs.abs().pow(2), sigma) + float(eps) * (_ms(w_acs) if ref is None else ref)
    return num / den


def _norm_stats(norm, x_acs, w_acs, stats=None, mask=None):
    """The stats a transfer net normalizes by. norm "image" (nets before 2026-12-03): the input's
    whole-image numbers, so a crop and its full slice differ. norm "mask": `stats` when given (a
    training crop carries its full slice's), else the in-mask stats of the full slice `mask`."""
    if norm == "image":
        return slice_stats(x_acs, w_acs)
    if stats is not None:
        return {k: stats[k].reshape(-1, 1, 1, 1) for k in STAT_KEYS}
    if mask is None:
        raise ValueError("a norm='mask' transfer net needs the slice's anatomy mask (mask=) or its "
                         "slice_stats (stats=)")
    return slice_stats(x_acs, w_acs, mask)


def local_affine(w_acs, x_acs, sigma, eps=0.01):
    """(a, b) of the guided filter: x_acs ~ a w_acs + b over a Gaussian window, complex,
    a = cov(x, w) / (var(w) + eps mean|w|^2), b = mean(x) - a mean(w)."""
    mw, mx = gauss_blur(w_acs, sigma), gauss_blur(x_acs, sigma)
    cov = gauss_blur(x_acs * w_acs.conj(), sigma) - mx * mw.conj()
    var = (gauss_blur(w_acs.abs().pow(2), sigma) - mw.abs().pow(2)).clamp_min(0)
    a = cov / (var + float(eps) * _ms(w_acs))
    return a, mx - a * mw


def _ri(*xs):
    return torch.cat([torch.cat([x.real, x.imag], 1) for x in xs], 1)


class AcsContrastTransfer(nn.Module):
    """x_syn = T(w, x_acs, w_acs): the guide w carried into the target's contrast, calibrated on
    this slice's ACS.

        a0        = local_gain(w_acs, x_acs, sigma, eps)       the ratio-image transfer (fixed)
        (dA, dB)  = UNet at 1/`down` resolution on [w, w_acs, x_acs, a0 w]  (normalized)
        x_aff     = (a0 + dA) w + dB                              a smooth LOCAL AFFINE map of w
        x_syn     = x_aff + r(w, x_acs, x_aff)                    a small full-res residual

    The affine part cannot invent structure -- every edge in x_aff is an edge of w, scaled; the
    residual is there for what a smooth map cannot do (fat suppressed in one place, not another
    within a window). Both last layers start at zero, so an untrained net IS the ratio-image
    transfer. Scale: inputs are divided by the slice's rms (w_acs for the guide, x_acs for the
    target), outputs multiplied back, so the net never sees absolute intensities. `norm`: where
    those rms come from (_norm_stats) -- "image" the input's whole image, "mask" the slice's anatomy.

    arch="unet" (2026-12-02) drops the affine structure: ONE full-resolution UNet (`width`,
    `levels`; 32 x 4 levels ~ 1.9M parameters) on the same normalized inputs predicts a residual
    over the ratio start, x_syn = a0 w + U(w, w_acs, x_acs, a0 w). The 0.5M affine net's output is
    blurred where PD edges do not predict PDFS ones (it falls back on its low-res offset dB); this
    is the plain capacity test. `down`, `hr_width`, `hr_depth` are unused by it."""

    def __init__(self, width=32, levels=3, down=4, hr_width=32, hr_depth=4, sigma=8.0, eps=0.01,
                 arch="affine", norm="image"):
        super().__init__()
        if arch not in ("affine", "unet"):
            raise ValueError(f"arch must be 'affine' or 'unet', got {arch!r}")
        if norm not in NORMS:
            raise ValueError(f"norm must be in {NORMS}, got {norm!r}")
        self.arch, self.norm = arch, norm
        self.down, self.sigma, self.eps = int(down), float(sigma), float(eps)
        if arch == "unet":
            self.net = _TinyUNet(8, 2, int(width), int(levels))
            heads = (self.net.head,)
            self.part_names = ("x_syn", "ratio start (a0 w)", None)
        else:
            self.low = _TinyUNet(8, 4, int(width), int(levels))
            hr, c = [], 6
            for _ in range(int(hr_depth) - 1):
                hr += [nn.Conv2d(c, int(hr_width), 3, padding=1, padding_mode="reflect"),
                       nn.ReLU()]
                c = int(hr_width)
            hr.append(nn.Conv2d(c, 2, 3, padding=1, padding_mode="reflect"))
            self.high = nn.Sequential(*hr)
            heads = (self.low.head, hr[-1])
            self.part_names = ("x_syn", "ratio start (a0 w)", "affine part")
        for head in heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, guide, x_acs, w_acs, return_parts=False, stats=None, mask=None):
        shape = guide.shape
        w, xa, wa = (t.reshape(-1, 1, *shape[-2:]) for t in (guide, x_acs, w_acs))
        H, W = w.shape[-2:]
        st = _norm_stats(self.norm, xa, wa, stats, mask)
        rw, rx = st["rw"], st["rx"]
        a0 = local_gain(wa, xa, self.sigma, self.eps, ref=rw.pow(2))
        x0 = a0 * w
        f = _ri(w / rw, wa / rw, xa / rx, x0 / rx)
        if self.arch == "unet":
            r = self.net(f)
            out = (x0 + torch.complex(r[:, 0:1], r[:, 1:2]) * rx).reshape(shape)
            return (out, x0.reshape(shape), x0.reshape(shape)) if return_parts else out
        lo = self.low(F.avg_pool2d(f, self.down, ceil_mode=True)) if self.down > 1 else self.low(f)
        lo = F.interpolate(lo, size=(H, W), mode="bilinear", align_corners=False)
        dA = torch.complex(lo[:, 0:1], lo[:, 1:2]) * (rx / rw)
        dB = torch.complex(lo[:, 2:3], lo[:, 3:4]) * rx
        x_aff = (a0 + dA) * w + dB
        r = self.high(_ri(w / rw, xa / rx, x_aff / rx))
        out = x_aff + torch.complex(r[:, 0:1], r[:, 1:2]) * rx
        out = out.reshape(shape)
        return (out, x0.reshape(shape), x_aff.reshape(shape)) if return_parts else out

    def extra_repr(self):
        n = sum(p.numel() for p in self.parameters())
        return (f"arch={self.arch}, " + (f"down={self.down}, " if self.arch == "affine" else "")
                + f"sigma={self.sigma}, eps={self.eps}, norm={self.norm}, params={n}")


def bridge_endpoints(guide, x_acs, w_acs, start="guide", sigma=2.0, eps=0.01, stats=None):
    """(x1, cond, rx) of AcsBridgeTransfer, everything in units of the slice's target scale
    rx = rms(x_acs) (test-time computable, so tau is slice-relative). `stats`: slice_stats (rx, rw,
    c); default the input's whole-image ones (norm "image"):

        start "guide"   x1 = c w / rx, c the complex least-squares gain of w_acs onto x_acs (one
                        number: the guide's global scale and phase put on the target's)
        start "ratio"   x1 = a0 w / rx, the ratio-image transfer (local_gain, sigma / eps)
        cond            planar [x1, x_acs / rx, w_acs / rms(w_acs)]  (6 real channels)
    """
    st = slice_stats(x_acs, w_acs) if stats is None else stats
    rw, rx = st["rw"], st["rx"]
    if start == "guide":
        x1 = st["c"] * guide / rx
    elif start == "ratio":
        x1 = local_gain(w_acs, x_acs, sigma, eps, ref=rw.pow(2)) * guide / rx
    else:
        raise ValueError(f"start must be 'guide' or 'ratio', got {start!r}")
    return x1, _ri(x1, x_acs / rx, w_acs / rw), rx


class _FiLMConvBlock(nn.Module):
    """fastMRI's ConvBlock (3x3 conv, InstanceNorm, LeakyReLU 0.2, twice; models/unet.py) with a
    FiLM of the bridge step after each InstanceNorm, h -> (1 + g) h + b. A step fed as a constant
    INPUT plane would not survive the first InstanceNorm (it removes each channel's mean), so it
    goes in here. g, b start at zero: an untrained FiLM is the identity."""

    def __init__(self, cin, cout, emb):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                                    nn.Conv2d(cout, cout, 3, padding=1, bias=False)])
        self.norms = nn.ModuleList([nn.InstanceNorm2d(cout), nn.InstanceNorm2d(cout)])
        self.films = nn.ModuleList([nn.Linear(emb, 2 * cout), nn.Linear(emb, 2 * cout)])
        for f in self.films:
            nn.init.zeros_(f.weight)
            nn.init.zeros_(f.bias)

    def forward(self, x, e):
        for conv, norm, film in zip(self.convs, self.norms, self.films):
            g, b = film(e)[:, :, None, None].chunk(2, dim=1)
            x = F.leaky_relu(norm(conv(x)) * (1 + g) + b, 0.2)
        return x


class StepNormUnet(nn.Module):
    """fastMRI VarNet's NormUnet (models/normunet.py), conditioned on the bridge step: the complex
    input channels go in planar ([Re ...; Im ...]), normalized by the mean / std of the real and
    the imaginary group, padded to a multiple of 2^pools, through fastMRI's UNet (`chans` at the
    top, doubling per pool; InstanceNorm + LeakyReLU) with a FiLM of the step in every conv block,
    and the 2 output channels un-normalized with the same group stats -> one complex image.

    The normalization and the InstanceNorms use the statistics of WHATEVER the net is given, so a
    crop and its full slice are not treated alike: train it on full slices (acs_transfer.py --crop
    >= the slice). chans 8, pools 4 ~ 0.5M parameters."""

    def __init__(self, n_in, chans=8, pools=4, emb=64):
        super().__init__()
        from models.sb_unet import timestep_embedding
        self._temb = timestep_embedding
        self.pools, self.emb = int(pools), int(emb)
        self.t_mlp = nn.Sequential(nn.Linear(self.emb, self.emb), nn.SiLU(),
                                   nn.Linear(self.emb, self.emb))
        ch = int(chans)
        self.down = nn.ModuleList([_FiLMConvBlock(2 * int(n_in), ch, self.emb)])
        for _ in range(self.pools - 1):
            self.down.append(_FiLMConvBlock(ch, 2 * ch, self.emb))
            ch *= 2
        self.mid = _FiLMConvBlock(ch, 2 * ch, self.emb)
        self.up_t, self.up = nn.ModuleList(), nn.ModuleList()
        for _ in range(self.pools):
            self.up_t.append(nn.Sequential(nn.ConvTranspose2d(2 * ch, ch, 2, stride=2, bias=False),
                                           nn.InstanceNorm2d(ch), nn.LeakyReLU(0.2)))
            self.up.append(_FiLMConvBlock(2 * ch, ch, self.emb))
            ch //= 2
        self.head = nn.Conv2d(2 * ch, 2, 1)

    def forward(self, x, t):
        """x: complex (B, n_in, H, W); t: (B,) bridge position in [0, 1] -> complex (B, 1, H, W)."""
        B, n, H, W = x.shape
        p = torch.cat([x.real, x.imag], dim=1)
        g = p.reshape(B, 2, -1)
        mean = g.mean(dim=2).view(B, 2, 1, 1)
        std = g.std(dim=2).view(B, 2, 1, 1).clamp_min(1e-6)
        p = (p.view(B, 2, n, H, W) - mean[:, :, None]) / std[:, :, None]
        p = p.view(B, 2 * n, H, W)
        m = 2 ** self.pools
        ph, pw = (-H) % m, (-W) % m
        pad = [pw // 2, pw - pw // 2, ph // 2, ph - ph // 2]
        p = F.pad(p, pad)
        e = self.t_mlp(self._temb(t * 1000.0, self.emb))
        stack = []
        for blk in self.down:
            p = blk(p, e)
            stack.append(p)
            p = F.avg_pool2d(p, 2)
        p = self.mid(p, e)
        for up_t, blk in zip(self.up_t, self.up):
            p = blk(torch.cat([up_t(p), stack.pop()], dim=1), e)
        p = self.head(p)[..., pad[2]:pad[2] + H, pad[0]:pad[0] + W]
        p = p * std + mean
        return torch.complex(p[:, 0:1], p[:, 1:2])


class AcsBridgeTransfer(nn.Module):
    """I2SB CONTRAST TRANSFER conditioned on the ACS (2026-12-02): a Brownian bridge from the
    guide (PD) to the target contrast (PDFS), x1 = the guide, x0 = the target, both in units of
    the slice's rms(x_acs) (bridge_endpoints). The regressor is the repo's ADM UNet (SBUnet), sized
    small, on [x_t, x1, x_acs, w_acs] (8 real channels): the ACS pair tells it this scan's
    fat suppression, which the guide alone cannot. No measurement beyond the ACS enters, so the
    output stays a GUIDE, independent of y's outer lines.

    Training: training_loss() -- x0-regression MSE at a uniform random bridge step (I2SB's).
    Inference: forward() runs the reverse bridge (`nfe` steps, ddpm posterior) `n_samples` times
    and returns their MEAN (one sample can hallucinate fine detail a downstream net would trust);
    in eval mode the noise is seeded (`sample_seed`), so every validation sees the same draws.
    return_parts: (mean, x1, the first sample).

    `backbone` (2026-12-03): "adm" -- the ADM UNet (SBUnet, `model_channels` ...); "normunet" --
    StepNormUnet (`nu_chans`, `nu_pools`; 8 x 4 ~ 0.5M), the fastMRI NormUnet with the step by
    FiLM, on the same inputs as complex channels [x_t, x1, x_acs / rx, w_acs / rw]. The NormUnet
    normalizes by its input's own statistics, so train it on full slices.

    `norm` (2026-12-03): where rx, rw and the start's gain c come from (_norm_stats). "image" -- the
    input's whole image -- made a 256 crop in training and a 640 x 368 slice at validation land on
    different scales (act_i2sb: train loss down, val PSNR negative); "mask" uses the slice's
    in-anatomy stats in both (training crops carry their full slice's)."""

    part_names = ("x_syn (mean of samples)", "bridge start x1", "one sample")

    def __init__(self, start="guide", tau=0.19, nfe=20, n_samples=1, sigma=2.0, eps=0.01,
                 model_channels=32, num_res_blocks=2, channel_mult=(1, 2, 2, 4),
                 attention_resolutions=(), image_size=256, n_points=1000, sample_seed=0,
                 norm="image", backbone="adm", nu_chans=8, nu_pools=4):
        super().__init__()
        from models.sb_unet import SBUnet
        if norm not in NORMS:
            raise ValueError(f"norm must be in {NORMS}, got {norm!r}")
        if backbone not in ("adm", "normunet"):
            raise ValueError(f"backbone must be 'adm' or 'normunet', got {backbone!r}")
        self.norm, self.backbone = norm, backbone
        self.start, self.tau, self.nfe = start, float(tau), int(nfe)
        self.n_samples, self.sigma, self.eps = int(n_samples), float(sigma), float(eps)
        self.n_points, self.sample_seed = int(n_points), int(sample_seed)
        if backbone == "normunet":
            self.unet = StepNormUnet(4, int(nu_chans), int(nu_pools))
        else:
            self.unet = SBUnet(C=8, out_channels=2, model_channels=int(model_channels),
                               num_res_blocks=int(num_res_blocks),
                               channel_mult=tuple(int(m) for m in channel_mult),
                               attention_resolutions=tuple(attention_resolutions),
                               image_size=int(image_size), kind="brownian", tau=self.tau,
                               n_points=self.n_points)      # its output conv starts at zero
        self._sched = {}

    def sched(self, device):
        from sb.base import build_schedule
        key = str(device)
        if key not in self._sched:
            self._sched[key] = build_schedule(kind="brownian", tau=self.tau,
                                              n_points=self.n_points, device=device)
        return self._sched[key]

    def predict(self, x_t, step, cond):
        if self.backbone == "normunet":            # cond back to complex [x1, x_acs, w_acs]
            cc = torch.complex(cond[:, 0::2], cond[:, 1::2])
            t = step.to(x_t.real.dtype) / max(self.n_points - 1, 1)
            return self.unet(torch.cat([x_t, cc], dim=1), t)
        out, _ = self.unet(torch.cat([_ri(x_t), cond], 1), step=step)
        return torch.complex(out[:, 0:1], out[:, 1:2])

    def training_loss(self, gt, guide, x_acs, w_acs, margin=0, stats=None, mask=None):
        """One I2SB step: x_t on the bridge between the target and x1 at a random step, the x0
        prediction's MSE relative to the target's energy (both inside a `margin` border)."""
        from sb.base import forward_sample, n_steps
        st = _norm_stats(self.norm, x_acs, w_acs, stats, mask)
        x1, cond, rx = bridge_endpoints(guide, x_acs, w_acs, self.start, self.sigma, self.eps, st)
        x0 = gt / rx
        sch = self.sched(x0.device)
        step = torch.randint(0, n_steps(sch), (x0.shape[0],), device=x0.device)
        pred = self.predict(forward_sample(sch, step, x0, x1), step, cond)
        m = int(margin)
        sl = (Ellipsis, slice(m, -m or None), slice(m, -m or None))
        return (pred - x0)[sl].abs().pow(2).mean() / x0[sl].abs().pow(2).mean().clamp_min(1e-30)

    @torch.no_grad()
    def forward(self, guide, x_acs, w_acs, return_parts=False, stats=None, mask=None):
        from sb.base import reverse_sample
        shape = guide.shape
        g, xa, wa = (t.reshape(-1, 1, *shape[-2:]) for t in (guide, x_acs, w_acs))
        st = _norm_stats(self.norm, xa, wa, stats, mask)
        x1, cond, rx = bridge_endpoints(g, xa, wa, self.start, self.sigma, self.eps, st)
        sch = self.sched(x1.device)

        def fn(x_t, step):
            return self.predict(x_t, torch.full((x_t.shape[0],), int(step), device=x_t.device,
                                                dtype=torch.long), cond)
        devs = [x1.device] if x1.device.type == "cuda" else []
        outs = []
        with torch.random.fork_rng(devices=devs, enabled=not self.training):
            if not self.training:
                torch.manual_seed(self.sample_seed)
            for _ in range(max(self.n_samples, 1)):
                outs.append(reverse_sample(sch, fn, x1, nfe=self.nfe, verbose=False)[0])
        mean = torch.stack(outs).mean(0)
        out = (mean * rx).reshape(shape)
        if return_parts:
            return out, (x1 * rx).reshape(shape), (outs[0] * rx).reshape(shape)
        return out

    def extra_repr(self):
        n = sum(p.numel() for p in self.parameters())
        return (f"backbone={self.backbone}, start={self.start}, tau={self.tau:g}, nfe={self.nfe}, "
                f"n_samples={self.n_samples}, norm={self.norm}, params={n}")


def build_transfer(params):
    """A checkpoint's `params` -> its transfer net: method "i2sb" -> AcsBridgeTransfer, else
    AcsContrastTransfer (checkpoints from before 2026-12-02 carry no method / arch)."""
    p = dict(params)
    if p.pop("method", "regress") == "i2sb":
        return AcsBridgeTransfer(**p)
    return AcsContrastTransfer(**p)


def load_frozen_transfer(spec):
    """{"params": {...ContrastTransfer kwargs}, "ckpt": path} -> the pretrained net, frozen, in
    eval mode. The checkpoint's model_state_dict (net_bestval.ckpt of a contrast_transfer run)."""
    if not isinstance(spec, dict) or "ckpt" not in spec:
        raise ValueError("guide_transfer must be {'params': {...}, 'ckpt': <path>}, got "
                         f"{spec!r}")
    net = ContrastTransfer(**(spec.get("params") or {}))
    sd = torch.load(spec["ckpt"], map_location="cpu", weights_only=False)
    net.load_state_dict(sd["model_state_dict"])
    for p in net.parameters():
        p.requires_grad_(False)
    return net.eval()
