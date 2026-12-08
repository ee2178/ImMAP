"""Figures for mcvarnet_talk.tex: real brain scans, and crops of the MC-VarNet paper's figures.

Writes PNGs (and one .dat for pgfplots) into figs/ next to this file.

Inputs (local copies, not in the repo):
  --fastmri   a fastMRI multicoil brain file (file_brain_AXT2_202_2020322.h5): the acquisition figure.
  --t1, --t2  a co-registered T1w / T2w pair on the same 1 mm grid (sub-CSI1_ses-16, BOLD5000 anatomy):
              the guided-reconstruction and corrupted-guide figures.
  --paper     the ICCV 2023 paper PDF: crops of Figs. 5, 6, 8 and 9. Needs pdftoppm (MiKTeX ships it).

    python make_figs.py --fastmri ... --t1 ... --t2 ... --paper ... --pdftoppm .../pdftoppm.exe
"""
import argparse
import gzip
import os
import struct
import subprocess
import tempfile

import h5py
import numpy as np
from PIL import Image
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, "figs")


# ---- io ------------------------------------------------------------------------------------------
def load_nifti(path):
    """Minimal NIfTI-1 reader (no nibabel here): data array in voxel order."""
    raw = gzip.open(path, "rb").read() if path.endswith(".gz") else open(path, "rb").read()
    dim = struct.unpack("<8h", raw[40:56])
    dtype = {2: np.uint8, 4: np.int16, 8: np.int32, 16: np.float32, 64: np.float64,
             512: np.uint16}[struct.unpack("<h", raw[70:72])[0]]
    offset = int(struct.unpack("<f", raw[108:112])[0])
    slope, inter = struct.unpack("<2f", raw[112:120])
    shape = dim[1:1 + dim[0]]
    a = np.frombuffer(raw, dtype, count=int(np.prod(shape)), offset=offset)
    a = a.reshape(shape, order="F").astype(np.float32)
    return a * slope + inter if slope not in (0.0, 1.0) else a


def save(img, name, lo=0.0, hi=None):
    """Grayscale PNG, clipped to [lo, hi] (hi defaults to the 99.5th percentile)."""
    hi = np.percentile(img, 99.5) if hi is None else hi
    u8 = (255 * np.clip((img - lo) / (hi - lo), 0, 1)).astype(np.uint8)
    Image.fromarray(u8).save(os.path.join(FIGS, name + ".png"))


def save_rgb(rgb, name):
    Image.fromarray((255 * np.clip(rgb, 0, 1)).astype(np.uint8)).save(
        os.path.join(FIGS, name + ".png"))


# ---- mri helpers ---------------------------------------------------------------------------------
def fft2c(x):
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(x, axes=(-2, -1)), norm="ortho"),
                           axes=(-2, -1))


def ifft2c(k):
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(k, axes=(-2, -1)), norm="ortho"),
                           axes=(-2, -1))


def random_columns(n, accel, center_fraction, seed):
    """fastMRI-style 1D random mask, as MC-VarNet's data/generate_mask_random.py builds it."""
    rng = np.random.RandomState(seed)
    n_low = int(round(n * center_fraction))
    prob = (n / accel - n_low) / (n - n_low)
    m = rng.uniform(size=n) < prob
    pad = (n - n_low + 1) // 2
    m[pad:pad + n_low] = True
    return m


def log_k(k):
    """log |k|, stretched between its 40th and 99.8th percentiles."""
    a = np.log(np.abs(k) + 1e-12)
    lo, hi = np.percentile(a, [40, 99.8])
    return np.clip((a - lo) / (hi - lo), 0, 1)


# ---- figures -------------------------------------------------------------------------------------
def acquisition(path, sl=8, coils=(6, 12, 11)):  # strong coils: top, left, lower right
    """Image -> coil images -> k-space -> sampled lines, from one fastMRI brain slice."""
    with h5py.File(path, "r") as f:
        k = f["kspace"][sl]                       # (coils, 640, 320), readout oversampled 2x
    coil_img = ifft2c(k)
    h = coil_img.shape[-2]
    coil_img = coil_img[:, h // 4: 3 * h // 4, :]  # drop readout oversampling -> 320 x 320
    coil_img = coil_img[:, ::-1, :]                # fastMRI brain is stored upside down
    rss = np.sqrt((np.abs(coil_img) ** 2).sum(0))
    # centre the head (a shift: k-space magnitudes are unchanged)
    coil_img = crop_centered(np.ascontiguousarray(coil_img), head_center(rss), rss.shape[-1])
    rss = np.sqrt((np.abs(coil_img) ** 2).sum(0))
    top = np.percentile(rss, 99.5)
    save(rss, "mri_x", hi=top)
    mask = random_columns(rss.shape[-1], accel=4, center_fraction=0.08, seed=0)
    for j, c in enumerate(coils):
        save(np.abs(coil_img[c]), f"mri_coil{j}", hi=np.percentile(np.abs(coil_img[c]), 99.7))
        kc = fft2c(coil_img[c])
        save(log_k(kc), f"mri_k{j}", hi=1.0)
        save(log_k(kc) * mask[None, :], f"mri_km{j}", hi=1.0)
    zf = np.sqrt((np.abs(ifft2c(fft2c(coil_img) * mask[None, None, :])) ** 2).sum(0))
    save(zf, "mri_zf", hi=top)


def head_center(img, frac=0.15):
    """Centre of the bounding box of the largest bright connected region (the head)."""
    fg = ndimage.binary_opening(img > frac * np.percentile(img, 99.5), iterations=2)
    lab, n = ndimage.label(fg)
    sizes = ndimage.sum(fg, lab, range(1, n + 1))
    rows, cols = np.nonzero(lab == 1 + int(np.argmax(sizes)))
    return (rows.min() + rows.max()) / 2, (cols.min() + cols.max()) / 2


def crop_centered(img, center, size):
    """size x size window (zero-padded) of img's last two axes, centred on center."""
    r0 = int(round(center[0] - size / 2))
    c0 = int(round(center[1] - size / 2))
    h, w = img.shape[-2:]
    out = np.zeros(img.shape[:-2] + (size, size), img.dtype)
    rs, cs = max(r0, 0), max(c0, 0)
    re, ce = min(r0 + size, h), min(c0 + size, w)
    out[..., rs - r0:re - r0, cs - c0:ce - c0] = img[..., rs:re, cs:ce]
    return out


def contrasts(t1_path, t2_path, z=170, row=None, size=224):
    s1 = np.rot90(load_nifti(t1_path)[:, :, z])    # (256, 176): anterior up
    s2 = np.rot90(load_nifti(t2_path)[:, :, z])
    s1 = s1 / np.percentile(s1, 99.5)
    s2 = s2 / np.percentile(s2, 99.5)
    center = head_center(s1 + s2)                  # one window for both: they are registered
    t1 = crop_centered(np.ascontiguousarray(s1), center, size)
    t2 = crop_centered(np.ascontiguousarray(s2), center, size)
    t1 /= np.percentile(t1, 99.5)
    t2 /= np.percentile(t2, 99.5)
    save(t1, "t1", hi=1.0)
    save(t2, "t2", hi=1.0)

    # the target as MC-VarNet sees it, in its two tasks (the guide is always fully sampled):
    # reconstruction: 4x 1D random columns, zero-filled
    mask = random_columns(t2.shape[1], accel=4, center_fraction=0.08, seed=42)
    save(np.abs(ifft2c(fft2c(t2) * mask[None, :])), "t2_zf", hi=1.0)
    save(np.tile(mask[None, :].astype(np.float32), (t2.shape[0], 1)), "mask_rec", hi=1.0)
    # super-resolution 4x: keep the central (h/4) x (w/4) block of k-space (gen_mask_for_SR)
    n = t2.shape[0]
    box = np.zeros_like(t2)
    box[n // 2 - n // 8: n // 2 + n // 8, n // 2 - n // 8: n // 2 + n // 8] = 1
    save(np.abs(ifft2c(fft2c(t2) * box)), "t2_lr", hi=1.0)
    save(box, "mask_sr", hi=1.0)

    # gradient magnitudes: a linear transform under which the two contrasts agree
    g1 = np.hypot(*np.gradient(ndimage.gaussian_filter(t1, 0.7)))
    g2 = np.hypot(*np.gradient(ndimage.gaussian_filter(t2, 0.7)))
    g1 /= np.percentile(g1, 99.5)
    g2 /= np.percentile(g2, 99.5)
    save(g1, "t1_grad", hi=1.0)
    save(g2, "t2_grad", hi=1.0)
    save_rgb(np.dstack([g1, g2, np.zeros_like(g1)]), "grad_overlay")

    # a line through the lateral ventricles: CSF is dark in T1, bright in T2
    if row is None:
        c = t2.shape[1] // 2
        row = int(np.argmax(t2[60:170, c - 6:c + 6].mean(1))) + 60
    with open(os.path.join(FIGS, "profile.dat"), "w") as f:
        f.write(f"# row {row} of the {t2.shape[0]}x{t2.shape[1]} slice (z={z})\npos t1 t2\n")
        for j in range(t2.shape[1]):
            f.write(f"{j} {t1[row, j]:.4f} {t2[row, j]:.4f}\n")
    print("profile row", row)
    return t1, t2


def corrupted_guides(t1, seed=0, zoom=(slice(80, 144), slice(80, 144))):
    """Full images plus a 4x nearest-neighbour zoom of the ventricles, where noise shows."""
    def save_with_zoom(img, name):
        save(img, name, hi=1.0)
        save(np.kron(img[zoom], np.ones((4, 4), np.float32)), name + "_zoom", hi=1.0)

    rng = np.random.RandomState(seed)
    save_with_zoom(t1, "t1")
    # noise on a 0-255 scale at the paper's levels (Fig. 8 runs sigma = 5 ... 15)
    for sigma in (5, 10, 15):
        save_with_zoom(t1 + rng.randn(*t1.shape) * sigma / 255, f"t1_noisy{sigma}")
    # misregistered guide: 4 degrees and 3 pixels of motion between the scans
    moved = ndimage.shift(ndimage.rotate(t1, 4.0, reshape=False, order=1), (3, -2), order=1)
    save_with_zoom(moved, "t1_moved")


def paper_crops(pdf, pdftoppm, dpi=250):
    """Crops of the paper's Figs. 5, 6, 8, 9. Boxes are in units of an 850 x 1100 page (100 dpi),
    scaled to dpi / 100; several boxes for one figure are stacked top to bottom."""
    s = dpi / 100.0
    boxes = {  # name: (page, [(left, top, right, bottom), ...])
        # BraTS recon 4x: row (a) and the column labels; row (b), the missing-guide case, left out
        "paper_fig5": (7, [(112, 92, 745, 198), (112, 298, 745, 312)]),
        "paper_fig6": (8, [(96, 92, 745, 228)]),    # noisy reference
        "paper_fig8": (8, [(62, 435, 409, 580)]),   # PSNR vs reference noise level
        "paper_fig9": (8, [(440, 275, 745, 400)]),  # learned common / unique components
    }
    with tempfile.TemporaryDirectory() as tmp:
        for name, (page, parts) in boxes.items():
            stem = os.path.join(tmp, f"p{page}")
            if not os.path.exists(f"{stem}.png"):
                subprocess.run([pdftoppm, "-r", str(dpi), "-f", str(page), "-l", str(page),
                                "-singlefile", "-png", pdf, stem], check=True,
                               stderr=subprocess.DEVNULL)
            with Image.open(f"{stem}.png") as page_img:
                crops = [page_img.convert("RGB").crop(tuple(int(v * s) for v in b))
                         for b in parts]
            out = Image.new("RGB", (crops[0].width, sum(c.height for c in crops)), "white")
            y = 0
            for c in crops:
                out.paste(c, (0, y))
                y += c.height
            out.save(os.path.join(FIGS, name + ".png"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fastmri", required=True)
    ap.add_argument("--t1", required=True)
    ap.add_argument("--t2", required=True)
    ap.add_argument("--paper", required=True)
    ap.add_argument("--pdftoppm", default="pdftoppm")
    a = ap.parse_args()
    os.makedirs(FIGS, exist_ok=True)
    acquisition(a.fastmri)
    t1, _ = contrasts(a.t1, a.t2)
    corrupted_guides(t1)
    paper_crops(a.paper, a.pdftoppm)
