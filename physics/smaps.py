import torch
import torch.fft as fft
import torch.nn.functional as F
import math
from typing import Tuple

### Sensitivity Map Estimation

def _virtual_coil(y: torch.Tensor, iters: int = 30):
    """Leading eigenvector of the image-wide coil covariance, (B, C).

    `sum_pixels y y^H` -- the coil combination with the most signal, i.e. the
    "virtual body coil" of Buehrer et al. (MRM 2007). Power iteration, not
    eigh: it is C x C and needs no LAPACK. Started from the strongest coil and
    rotated so that coil's weight is real, so the result (and hence the maps'
    global phase) is deterministic.
    """
    B, C = y.shape[:2]
    yf = y.reshape(B, C, -1)
    cov = yf @ yf.conj().transpose(-1, -2)                      # (B, C, C)
    cref = yf.abs().pow(2).sum(-1).argmax(dim=1)                # (B,)
    v = torch.zeros(B, C, 1, dtype=y.dtype, device=y.device)
    v[torch.arange(B, device=y.device), cref] = 1
    for _ in range(iters):
        v = cov @ v
        v = v / (v.abs().pow(2).sum(dim=1, keepdim=True).sqrt() + 1e-30)
    v = v[..., 0]
    ref = v[torch.arange(B, device=y.device), cref][:, None]
    return v * (ref / (ref.abs() + 1e-12)).conj()


def walsh(y: torch.Tensor, ks: int = 5, stride: int = 2,
          phase_ref: str = "virtual"):
    """
    Computes coil sensitivity maps using the Walsh method.
    Args:
        y: complex tensor of shape (B, C, H, W)
        ks: patch size
        stride: patch stride
        phase_ref: how each patch's eigenvector (defined only up to a phase)
            is rotated before the patches are interpolated together.
            "virtual" (default): so the maps' projection onto the virtual
                body coil (`_virtual_coil`) is real. That combination has
                signal wherever any coil does, so the reference is never
                noise.
            "strongest": so the strongest coil's map is real -- Sljiva's
                `walsh_smaps` exactly. With localised coils that coil is dark
                over part of the FOV, its phase there is noise, and the
                bilinear upsampling blends patches with unrelated phases:
                the dark regions come out with cancellation artifacts.
    Returns:
        smaps: sensitivity maps of shape (B, C, H, W)
    """
    if phase_ref not in ("virtual", "strongest"):
        raise ValueError(
            f"phase_ref must be 'virtual' or 'strongest', got {phase_ref!r}")
    B, C, H, W = y.shape

    # Handle unfolding for complex tensors
    unfolded_real = F.unfold(y.real, kernel_size=(ks, ks), stride=stride)
    unfolded_imag = F.unfold(y.imag, kernel_size=(ks, ks), stride=stride)
    unfolded = torch.complex(unfolded_real, unfolded_imag)  # (B, C*ks*ks, Npatch)
    Npatch = unfolded.shape[-1]

    # (B, Npatch, C, ks*ks)
    Yp = unfolded.view(B, C, ks*ks, Npatch).permute(0, 3, 2, 1)  # (B, Npatch, ks*ks, C)

    # Covariance per patch
    X = torch.matmul(Yp.transpose(-1, -2).conj(), Yp)  # (B, Npatch, C, C)

    # SVD
    U, S, Vh = torch.linalg.svd(X, full_matrices=False)
    Q = U[..., 0]  # (B, Npatch, C)

    # Phase alignment per patch. Q is conj(s) up to a phase, so rotating Q by
    # conj(sgn(t)) makes s's reference component real and positive.
    if phase_ref == "virtual":
        w = _virtual_coil(y)                                     # (B, C)
        t = (Q * w[:, None, :]).sum(dim=-1, keepdim=True)        # (B, Npatch, 1)
        Q = Q * t.conj().sgn()
    else:
        power = y.abs().pow(2).sum(dim=(2, 3))  # (B, C)
        Cref = power.argmax(dim=1)
        for b in range(B):
            ref = Q[b, :, Cref[b]]
            Q[b] *= ref.conj().sgn().unsqueeze(-1)

    # Reshape to low-res maps
    Hp = (H - ks) // stride + 1
    Wp = (W - ks) // stride + 1
    smaps_p = Q.permute(0, 2, 1).reshape(B, C, Hp, Wp)

    # Upsample to full size
    smaps_real = F.interpolate(smaps_p.real, size=(H, W), mode='bilinear', align_corners=False)
    smaps_imag = F.interpolate(smaps_p.imag, size=(H, W), mode='bilinear', align_corners=False)
    smaps = torch.complex(smaps_real, smaps_imag)

    # Normalize
    norm = smaps.abs().pow(2).sum(dim=1, keepdim=True)
    smaps /= (norm.sqrt() + 1e-8)
    # resolve_conj: a lazy conj view breaks view_as_real downstream (E2EVarNet)
    return smaps.conj().resolve_conj()

# Matrices per eigh call. Large CUDA batches of small Hermitian matrices are routed to cuSOLVER's
# batched solver, which on some torch / CUDA builds refuses the call outright at its buffer-size
# query (CUSOLVER_STATUS_INVALID_VALUE, seen 2026-11-05 on the knee ESPIRiT job with 4 x 8192
# complex 15x15 matrices per call). Splitting is exact -- each matrix is decomposed on its own.
EIGH_MAX_BATCH = 4096


def _eigh_batched(G: torch.Tensor, max_batch: int = EIGH_MAX_BATCH):
    """torch.linalg.eigh over (..., n, n) in sub-batches of at most `max_batch` matrices, with a
    CPU retry for any sub-batch the GPU solver refuses. Same eigenpairs as one eigh call."""
    if not bool(torch.isfinite(G.real).all() & torch.isfinite(G.imag).all()
                if G.is_complex() else torch.isfinite(G).all()):
        raise ValueError("ESPIRiT: the per-pixel calibration matrices contain NaN/Inf -- the "
                         "k-space (or its ACS region) is not finite")
    n = G.shape[-1]
    Gf = G.reshape(-1, n, n)
    w = torch.empty(Gf.shape[:-1], device=G.device, dtype=G.real.dtype)
    v = torch.empty_like(Gf)
    for i in range(0, Gf.shape[0], max_batch):
        g = Gf[i:i + max_batch]
        try:
            wi, vi = torch.linalg.eigh(g)
        except RuntimeError:                     # torch.linalg.LinAlgError is a RuntimeError
            if g.device.type == "cpu":
                raise
            wi, vi = torch.linalg.eigh(g.cpu())
            wi, vi = wi.to(g.device), vi.to(g.device)
        w[i:i + max_batch], v[i:i + max_batch] = wi, vi
    return w.reshape(G.shape[:-1]), v.reshape(G.shape)



# ---------------------------------------------------------------------------
# ESPIRiT's per-pixel step, the DualCDL way (DualCDL code/mri/espirit.py _gram, _square_top;
# notes/dualcdl_borrowables.md). espirit(method="fast").
_LAG_DFT = {}


def _lag_gram(Vkernel_flipped, Nx, Ny, ks):
    """G (B, Nx, Ny, C, C) = (1/ks^2) sum_n Vk_n Vk_n^H, with Vk the kernels' image-domain
    images exactly as espirit's accumulation builds them (fftshift(ifft2(k, s=(Nx, Ny))) Nx Ny),
    WITHOUT the C x n full-grid FFTs. Vk_cn(f) = sum_q k_cn(q) e^{2 pi i q (f - N//2) / N}, so

        G_cd(f) = (1/ks^2) sum_w rho_cd(w) e^{2 pi i w (f - N//2) / N},
        rho_cd(w) = sum_n sum_q k_cn(q) conj(k_dn(q - w)),   |w_i| < ks,

    rho from FFTs of size 2 ks - 1 (no wrap: the kernels span ks), G from two small DFT
    matrices. The same G to rounding (tests/test_espirit_fast.py)."""
    B, C, K = Vkernel_flipped.shape[:3]
    L = 2 * ks - 1
    KT = torch.fft.fft2(Vkernel_flipped, s=(L, L))                          # (B, C, K, L, L)
    rho = torch.fft.ifft2(torch.einsum("bcnij,bdnij->bcdij", KT, KT.conj()))
    rho = torch.roll(rho, shifts=(ks - 1, ks - 1), dims=(-2, -1))           # index i: w = i-(ks-1)
    key = (Nx, Ny, ks, str(rho.device), rho.dtype)
    if key not in _LAG_DFT:
        w = torch.arange(-(ks - 1), ks, dtype=torch.float64)
        fx = torch.arange(Nx, dtype=torch.float64) - Nx // 2
        fy = torch.arange(Ny, dtype=torch.float64) - Ny // 2
        _LAG_DFT[key] = (torch.exp(2j * math.pi * torch.outer(fx, w) / Nx).to(rho.device, rho.dtype),
                         torch.exp(2j * math.pi * torch.outer(fy, w) / Ny).to(rho.device, rho.dtype))
    Ex, Ey = _LAG_DFT[key]
    return torch.einsum("xi,bcdij,yj->bxycd", Ex, rho, Ey) / ks ** 2


SQUARE_CHUNK = 1 << 16      # pixels per squaring call: bounds its temporaries


def _square_top(G, squarings=12):
    """The leading eigenpair (lam (...), v (..., C)) of Hermitian PSD G (..., C, C) by repeated
    squaring: G^(2^s) tends to lam_1^(2^s) v v^H, so its column of largest diagonal is a
    multiple of v (the rest left at (lam_2/lam_1)^(2^s)); one product with G and the Rayleigh
    quotient finish it. Rescaled to unit trace every 4th squaring and the last. Batched
    matmuls only, in place of cuSOLVER's batched eigh (DualCDL's "csquare"). Strict float32:
    TF32 is switched off around it (models/groupcdl.py sets matmul precision "high")."""
    def unit(P):
        return P / torch.einsum("...ii->...", P).real.clamp_min(1e-30)[..., None, None]
    keep = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        P = unit(G)
        for i in range(squarings):
            P = P @ P
            if i % 4 == 3 or i == squarings - 1:
                P = unit(P)
        j = torch.einsum("...ii->...i", P).real.argmax(-1)
        u = G @ torch.take_along_dim(P, j[..., None, None], -1)               # (..., C, 1)
        u = u / torch.linalg.vector_norm(u, dim=-2, keepdim=True).clamp_min(1e-30)
        lam = (u.conj() * (G @ u)).sum((-2, -1)).real
    finally:
        torch.backends.cuda.matmul.allow_tf32 = keep
    return lam, u[..., 0]


def espirit(
    kspace: torch.Tensor,  # (B, C, Nx, Ny)
    acs_size: Tuple[int, int] = (24, 24),
    kernel_size: int = 8,
    thresh_rowspace: float = 0.05,
    thresh_eig: float = 0.95,
    rtol: float = 1e-3,
    maxit: int = 100,
    block_size: int = 8192,
    method = "eigdecomp",
    return_lam: bool = False,
    subspace: str = "svd",
    squarings: int = 12,
):
    """ESPIRiT maps (B, C, Nx, Ny), zero where the top eigenvalue lam <= thresh_eig.

    method    "eigdecomp" (G accumulated from the kernels' full-grid images, batched eigh),
              "power", or "fast" (G from the kernels' lags, the top eigenpair by `squarings`
              repeated squarings; DualCDL's route, tests/test_espirit_fast.py).
    subspace  the calibration's signal subspace: "svd" (the SVD of the Hankel matrix A, on its
              device) or "gram" (the float64 eigendecomposition of A^H A on the CPU, DualCDL's
              calibrate(subspace="gram"): the same subspace to rounding -- G depends on the
              subspace only -- without cuSOLVER's SVD, 52 ms on an L40S).

    lam is in [0, 1] and scale-free (the row-space cut is relative to the largest singular
    value), so the support depends on thresh_eig / thresh_rowspace, never on the k-space scale.
    `return_lam=True` also returns lam (B, Nx, Ny): the support at ANY threshold is lam > t, so
    one call can be re-thresholded (scripts/check_espirit_support.py)."""
    B, C, Nx, Ny = kspace.shape
    ks = kernel_size
    device, dtype = kspace.device, kspace.dtype
    # 1) ACS extraction
    ax, ay = acs_size
    cx, cy = Nx // 2, Ny // 2
    kspace_acs = kspace[:, :, cx - ax // 2 : cx + ax // 2, cy - ay // 2 : cy + ay // 2]

    # 2) Hankel matrix (patches)
    patches = (
        kspace_acs.permute(0, 2, 3, 1)
        .unfold(1, ks, 1)
        .unfold(2, ks, 1)
        .reshape(B, -1, ks * ks * C)
    )

    # 3) SVD (or the eigendecomposition of A^H A: S^2 its eigenvalues, V its eigenvectors)
    if subspace == "gram":
        A64 = patches.to("cpu", torch.complex128)
        ev, V = torch.linalg.eigh(A64.mH @ A64)                    # ascending
        S = ev.flip(-1).clamp_min(0).sqrt().to(torch.float32).to(device)
        V = V.flip(-1).to(device, dtype)
    elif subspace == "svd":
        _, S, Vh = torch.linalg.svd(patches, full_matrices=False)
        V = Vh.conj().transpose(-2, -1)
    else:
        raise ValueError(f"subspace must be 'svd' or 'gram', got {subspace!r}")

    # 4) Row-space truncation (vectorized; 1 sync total)
    #
    # PER SAMPLE, THOUGH THE STACK IS SHARED. `counts` differs from slice to
    # slice, so slicing everything to `counts.max()` gave every slice the
    # WIDEST retention in its batch -- and retaining extra basis vectors can
    # only raise the eigenvalue map (keep the complete basis and lam == 1
    # everywhere), so those slices came out with a DILATED support. It also
    # made the maps depend on which slices shared a chunk, i.e. on
    # make_espirit_smaps.py's `--chunk`, which is meant to be a pure memory
    # knob.
    #
    # Zeroing the tail is exactly equivalent to dropping it: every downstream
    # use of V is a sum over kernels (lam = sum_k |v_k^H q|^2 / ks^2, and
    # G = sum_k v_k v_k^H), so a zero kernel contributes nothing. Only the
    # padded width is shared now, not the retention.
    counts = (S >= thresh_rowspace * S[:, :1]).sum(dim=1)   # (B,)
    Nbasis = int(counts.max().clamp_min(1).item())
    V = V[:, :, :Nbasis]
    keep = (torch.arange(Nbasis, device=device)[None, :]
            < counts.clamp_min(1)[:, None])                # (B, Nbasis)
    V = V * keep[:, None, :]
    # 5) Kernels → image domain
    Vkernel = (
        V.permute(0, 2, 1)
        .reshape(B, Nbasis, C, ks, ks)
        .permute(0, 2, 1, 3, 4)
    )  # (B, C, K, ks, ks)

    if method == "fast":
        # DualCDL's route: G from the kernels' cross-correlations on (2 ks - 1)^2 lags (no C x
        # n full-grid FFTs, no Vk at all) and the top eigenpair by repeated squaring (no
        # batched eigh). Same G to rounding; the maps agree with "eigdecomp" after the phase
        # reference below wherever lam_1 is separated from lam_2.
        G = _lag_gram(Vkernel.flip(-2, -1), Nx, Ny, ks).reshape(B, Nx * Ny, C, C)
        G = 0.5 * (G + G.conj().transpose(-1, -2))
        lam = torch.empty(B, Nx * Ny, device=device, dtype=torch.float32)
        Q = torch.empty(B, Nx * Ny, C, device=device, dtype=dtype)
        for p0 in range(0, Nx * Ny, SQUARE_CHUNK):
            p1 = min(p0 + SQUARE_CHUNK, Nx * Ny)
            lam[:, p0:p1], Q[:, p0:p1] = _square_top(G[:, p0:p1], squarings)
        del G
        lam, Q = lam.reshape(B, Nx, Ny), Q.reshape(B, Nx, Ny, C)
        mask = lam > thresh_eig
        smaps = (mask[..., None] * Q).permute(0, 3, 1, 2).conj()
        return _espirit_finish(smaps, kspace_acs, lam, B, device, return_lam)

    # Avoid explicit pad allocation: implicit zero-pad via s=(Nx,Ny)
    # FLIP the kernels first. The rows of V are CORRELATION kernels (the
    # Hankel patches are raster-ordered k-space neighbourhoods), and the
    # image-domain operator is their CONVOLUTION -- k(-n), not k(n). Without
    # the flip every map comes out point-reflected through the FOV centre:
    # on a phantom with known maps, coherence with the truth was 0.54 and
    # the SENSE model residual 0.82; with it, 1.000 and 0.008, on odd and
    # even grids alike. (Flipping the OUTPUT instead is a pixel off on even
    # grids -- the reflection is about the fftshift centre.)
    Vk = torch.fft.ifft2(Vkernel.flip(-2, -1), s=(Nx, Ny), dim=(-2, -1))
    # Scale IN PLACE. `fftshift(Vk) * c` held three full-grid copies at once --
    # the ifft output, the shift and the product -- and this tensor, coils x
    # kernels x Nx x Ny, is the memory peak of the whole function.
    Vk = torch.fft.fftshift(Vk, dim=(-2, -1))
    Vk.mul_(Nx * Ny)

    # Vk: (B, C, K, Nx, Ny) -> (B, P, C, K)
    Vk = Vk.reshape(B, C, Nbasis, -1).permute(0, 3, 1, 2)
    P = Vk.shape[1]

    if method == "power":
        # 6) Power method
        Q = torch.randn(B, P, C, device=device, dtype=dtype)
        Q = Q / (Q.norm(dim=-1, keepdim=True) + 1e-12)

        for _ in range(maxit):
            Q_new = torch.empty_like(Q)

            for p0 in range(0, P, block_size):
                p1 = min(p0 + block_size, P)
                Vblk = Vk[:, p0:p1]   # (B, Pb, C, K)
                Qblk = Q[:, p0:p1]    # (B, Pb, C)

                tmp = torch.einsum("bpck,bpc->bpk", Vblk.conj(), Qblk)
                Q_new[:, p0:p1] = torch.einsum("bpck,bpk->bpc", Vblk, tmp)

            Q_new = Q_new / (Q_new.norm(dim=-1, keepdim=True) + 1e-12)

            # still a sync (Python if), but only once per iter
            if (Q_new - Q).norm() < rtol:
                Q = Q_new
                break
            Q = Q_new

        # 7) Eigenvalue estimate
        lam = torch.empty(B, P, device=device, dtype=torch.float32)

        for p0 in range(0, P, block_size):
            p1 = min(p0 + block_size, P)
            Vblk = Vk[:, p0:p1]
            Qblk = Q[:, p0:p1]

            tmp = torch.einsum("bpck,bpc->bpk", Vblk.conj(), Qblk)
            lam[:, p0:p1] = (tmp.abs() ** 2).sum(dim=-1).real / (ks ** 2)

        lam = lam.reshape(B, Nx, Ny)
        Q = Q.reshape(B, Nx, Ny, C)
    elif method == "eigdecomp":
        # STOLEN FROM ESPIRIT_SOFT
        # 6) Pointwise Hermitian eigendecomposition (replaces power method)
        #    G_q = (1/ks^2) Vk Vk^H is C×C, PSD; eigh gives ALL eigenpairs.
        M = 1
        Q = torch.empty(B, P, C, M, device=device, dtype=dtype)
        lam = torch.empty(B, P, M, device=device, dtype=torch.float32)
        for p0 in range(0, P, block_size):
            p1 = min(p0 + block_size, P)
            Vblk = Vk[:, p0:p1]                                      # (B, Pb, C, K)
            Gq = torch.einsum("bpck,bpdk->bpcd",
                          Vblk, Vblk.conj()) / (ks ** 2)         # (B, Pb, C, C)
            w, v = _eigh_batched(Gq)                                 # w ascending
            lam[:, p0:p1] = w[..., -M:].flip(-1)                    # [λ1, λ2, ...] desc
            Q[:, p0:p1] = v[..., -M:].flip(-1)                    # matching vectors

        Q = Q.reshape(B, Nx, Ny, C)
        lam = lam.reshape(B, Nx, Ny)

    # 8) Threshold & normalize
    mask = lam > thresh_eig
    smaps = (mask[..., None] * Q).permute(0, 3, 1, 2).conj()

    # PHASE REFERENCE: THE STRONGEST COIL, not coil 0.
    #
    # Maps are defined only up to a per-pixel phase, and this fixes it by
    # rotating every map so the reference coil's is real and positive. That
    # choice propagates: the ground truth the nets are trained on is
    # `x = sum_c conj(s_c) c_c`, so wherever the reference coil is DARK its
    # phase is noise and x inherits it. A complex-valued unrolled net then has
    # to reproduce noise; E2E-VarNet, which outputs RSS magnitude, never sees
    # it -- so a bad reference penalises one side of that comparison only.
    #
    # `smaps[:, :1]` (coil 0, a fixed element of the array that is dark over
    # much of the head) was a porting slip. Sljiva picks the coil with the most
    # ACS energy -- `src/solver.jl`, `Cref = argmax(...)` -- and so does
    # `walsh` above, which is why those two agreed with each other and this did
    # not.
    #
    # PER SAMPLE, where Sljiva sums the energy over the batch too. Sharing one
    # reference across a batch would make a slice's maps depend on which slices
    # it was chunked with, which is exactly the coupling the row-space mask
    # above exists to avoid; the two differ only when slices of one volume
    # disagree on their strongest coil.
    return _espirit_finish(smaps, kspace_acs, lam, B, device, return_lam)


def _espirit_finish(smaps, kspace_acs, lam, B, device, return_lam):
    """The phase reference (the strongest coil, per sample; see espirit) and the return."""
    energy = kspace_acs.abs().pow(2).sum(dim=(-2, -1))          # (B, C)
    cref = energy.argmax(dim=1)                                 # (B,)
    ref = smaps[torch.arange(B, device=device), cref][:, None]  # (B, 1, Nx, Ny)
    smaps = smaps * (ref / (ref.abs() + 1e-12)).conj()
    # A product of conj views can come back as a lazy conj view on torch 2.x,
    # and view_as_real refuses those (E2EVarNet's given-maps path).
    if return_lam:
        return smaps.resolve_conj(), lam
    return smaps.resolve_conj()

def espirit_soft(
    kspace: torch.Tensor,  # (B, C, Nx, Ny)
    acs_size: Tuple[int, int] = (24, 24),
    kernel_size: int = 8,
    thresh_rowspace: float = 0.05,
    thresh_eig: float = 0.9,
    num_maps: int = 2,
    block_size: int = 8192,
):
    B, C, Nx, Ny = kspace.shape
    ks = kernel_size
    M = num_maps
    device, dtype = kspace.device, kspace.dtype
    assert 1 <= M <= C, "num_maps must be in [1, C]"

    # 1) ACS extraction
    ax, ay = acs_size
    cx, cy = Nx // 2, Ny // 2
    kspace_acs = kspace[:, :, cx - ax // 2 : cx + ax // 2, cy - ay // 2 : cy + ay // 2]

    # 2) Hankel matrix (patches)
    patches = (
        kspace_acs.permute(0, 2, 3, 1)
        .unfold(1, ks, 1)
        .unfold(2, ks, 1)
        .reshape(B, -1, ks * ks * C)
    )

    # 3) SVD
    _, S, Vh = torch.linalg.svd(patches, full_matrices=False)
    V = Vh.conj().transpose(-2, -1)

    # 4) Row-space truncation (vectorized; 1 sync total)
    # Per sample, with the tail ZEROED rather than the stack sliced to the
    # batch maximum -- see `espirit` for why sharing the retention dilates the
    # support of every slice but the widest one. G is a sum over kernels, so a
    # zero kernel contributes nothing.
    counts = (S >= thresh_rowspace * S[:, :1]).sum(dim=1)   # (B,)
    Nbasis = int(counts.max().clamp_min(1).item())
    V = V[:, :, :Nbasis]
    keep = (torch.arange(Nbasis, device=device)[None, :]
            < counts.clamp_min(1)[:, None])                # (B, Nbasis)
    V = V * keep[:, None, :]

    # 5) Kernels → image domain
    Vkernel = (
        V.permute(0, 2, 1)
        .reshape(B, Nbasis, C, ks, ks)
        .permute(0, 2, 1, 3, 4)
    )  # (B, C, K, ks, ks)
    # FLIP the kernels first. The rows of V are CORRELATION kernels (the
    # Hankel patches are raster-ordered k-space neighbourhoods), and the
    # image-domain operator is their CONVOLUTION -- k(-n), not k(n). Without
    # the flip every map comes out point-reflected through the FOV centre:
    # on a phantom with known maps, coherence with the truth was 0.54 and
    # the SENSE model residual 0.82; with it, 1.000 and 0.008, on odd and
    # even grids alike. (Flipping the OUTPUT instead is a pixel off on even
    # grids -- the reflection is about the fftshift centre.)
    Vk = torch.fft.ifft2(Vkernel.flip(-2, -1), s=(Nx, Ny), dim=(-2, -1))
    Vk = torch.fft.fftshift(Vk, dim=(-2, -1)) * (Nx * Ny)
    # Vk: (B, C, K, Nx, Ny) -> (B, P, C, K)
    Vk = Vk.reshape(B, C, Nbasis, -1).permute(0, 3, 1, 2)
    P = Vk.shape[1]

    # 6) Pointwise Hermitian eigendecomposition (replaces power method)
    #    G_q = (1/ks^2) Vk Vk^H is C×C, PSD; eigh gives ALL eigenpairs.
    maps = torch.empty(B, P, C, M, device=device, dtype=dtype)
    lams = torch.empty(B, P, M, device=device, dtype=torch.float32)
    for p0 in range(0, P, block_size):
        p1 = min(p0 + block_size, P)
        Vblk = Vk[:, p0:p1]                                      # (B, Pb, C, K)
        Gq = torch.einsum("bpck,bpdk->bpcd",
                          Vblk, Vblk.conj()) / (ks ** 2)         # (B, Pb, C, C)
        w, v = _eigh_batched(Gq)                                 # w ascending
        lams[:, p0:p1] = w[..., -M:].flip(-1)                    # [λ1, λ2, ...] desc
        maps[:, p0:p1] = v[..., -M:].flip(-1)                    # matching vectors

    maps = maps.reshape(B, Nx, Ny, C, M)
    lams = lams.reshape(B, Nx, Ny, M)

    # 7) Per-map threshold & normalize
    mask = (lams > thresh_eig)                                   # (B, Nx, Ny, M)
    smaps = maps.permute(0, 4, 3, 1, 2).conj()                   # (B, M, C, Nx, Ny)
    smaps = smaps * mask.permute(0, 3, 1, 2)[:, :, None]
    # Phase referenced to the STRONGEST COIL, per sample, as in `espirit` --
    # see the note there for why coil 0 put noise into the ground-truth phase.
    energy = kspace_acs.abs().pow(2).sum(dim=(-2, -1))           # (B, C)
    cref = energy.argmax(dim=1)                                  # (B,)
    ref = smaps[torch.arange(B, device=device), :, cref][:, :, None]
    smaps = smaps * (ref / (ref.abs() + 1e-12)).conj()
    # A product of conj views can come back as a lazy conj view on torch 2.x,
    # and view_as_real refuses those (E2EVarNet's given-maps path).
    return smaps.resolve_conj()                                                 # (B, M, C, Nx, Ny)
