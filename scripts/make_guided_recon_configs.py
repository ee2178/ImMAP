#!/usr/bin/env python3
"""
Configs for GUIDED reconstruction on fastMRI knee: PDFS main contrast, PD guide (TGVN's setup).

Trained under the SAME settings as the one-shot recon grid -- not TGVN's own recipe -- so the
comparison is like for like at the grid's compute (one training budget for every cell). A cell
is (main R, model, guide R); guide R = 1 is a fully-sampled guide, and unguided models get only
that cell. Runs land in trained_nets/guided_recon/knee/<RUN_TAG>/<cell>.

THE R8 SWEEP (the default cells; torch/guided_recon_knee.sbatch):

    lpdsnet_R8          LPDSNet, NO guide (the unguided baseline, on the same PDFS data)
    lggs_R8_g1          vanilla LGGS at Sljiva's grid point, phase-invariant similarity (triton)
    tgvn_c6_R8_g1       TGVN, E2E-VarNet width, 6 cascades, fully-sampled guide
    e2evarnet_R8        the published E2E-VarNet, NO guide (2026-11-25): its own coil maps,
                        12 cascades -- a second unguided baseline next to LPDSNet

Since 2026-11-13 (user's call): vanilla LGGS only -- the guide-W / guide-conv / transfer variants
showed no visual difference -- and TGVN at 6 cascades only (deeper TGVN is noticeably slower than
LGGS). The 12 / 10 / 8 cascade cells (tgvn_c12, tgvn_c10, tgvn_c8) stay available by name.

BRIDGE STARTS (after the TGVN depth is settled; torch/bridge_start_knee.sbatch): i2sb-TGVN at
one depth N from each starting point,

    sbtgvn_cN_guide_R8_g1     x1 = the guide (PD) image: contrast translation
    sbtgvn_cN_adjoint_R8_g1   x1 = zero-filled E^H y
    sbtgvn_cN_acs_R8_g1       x1 = the mask's centre lines only (alias-free low-pass)

each with its own tau from config/knee/guided/bridge_tau/<start>_R<R>_<NORMALIZATION>.json
(scripts/calibrate_recon_bridge.py --json; the launcher writes it on first use).

Also available: tgvn / sbtgvn (12 cascades, the first set's names), varnet_img (TGVN's matched
no-guide E2E-VarNet).

What is inherited, from what scripts/make_mg_recon_configs.py writes TODAY for knee at that R:
    mri          the measured protocol: measured k-space + AWGN, online ESPIRiT, center_frac,
                 adjust_accel OFF (2026-11-17), uniform mask (taken from the lpdsnet cell)
    training     steps, epochs, val cadence, noise range, val noise / seed, loss, clip
    optimizer    Adam at the grid's lpdsnet LR for EVERY cell (LGGS included, not mggrouplpds' 2e-4)
    scheduler    cosine over the grid's step count
    (LR, eta_min and clip are replaced by Sljiva's for EVERY cell when TRAIN_RECIPE="sljiva")
    data         slice ranges, organ_mask_source (NOT scale_fac: per contrast, set below)
    lpdsnet      its whole model block, from the grid's lpdsnet cell

What is set here:
    data.name    fastmri_paired: TGVN's patient-level PD/PDFS splits
                 (config/knee/guided/splits/), raw k-space from fastMRI train AND val
    target       the OFFLINE SENSE image of the PDFS volume (ESPIRiT, ACS 32, from the full
                 k-space; PDFS_MAPS, written by torch/espirit_knee_pairs.sbatch) -- not TGVN's RSS.
                 Every model is scored on |.| against it; i2sb-TGVN still bridges to the
                 combination under the operator's own (online) maps, x0_source "operator",
                 since the offline maps' phase reference is not the operator's.
    guide        mri.guide_R: the PD scan undersampled by equispaced lines with no centre
                 (TGVN's side mask), redrawn per training step; 1 = fully sampled. Cells with
                 guide_acs (the *_gacs cells, 2026-12-05) give the guide a GUIDE_ACS_LINES centre
                 block, and their joint recons the guide's own online maps from it
                 (mri.guide_smaps "online", training/joint_recon.py)
    TGVN         upstream defaults (12 cascades, 18 chans) + a noise-level plane in each
                 regularizer (cond_sigma; upstream TGVN takes no noise level), on the
                 OPERATOR'S online ESPIRiT maps (use_smaps) instead of its own SensitivityModel:
                 the same maps i2sb-TGVN and LPDSNet get, so the comparison differs in the
                 method, not in who estimates the coil maps (decided 2026-11-05; at the reduced
                 budget, not learning the maps also makes TGVN's job easier)
    i2sb-TGVN    BridgeTGVN: the same TGVN, on the operator's (online ESPIRiT) maps, started at
                 x_t, conditioned on the bridge position and sigma_n; complex-MSE loss (the
                 bridge state is complex; the grid's magnitude NL1+NL2 cannot train it). Its
                 tau is TAU below, intensity-relative per slice (TAU_SCALE / TAU_REF);
                 calibrate with scripts/calibrate_recon_bridge.py.

    python scripts/make_guided_recon_configs.py                  # the R8 sweep
    python scripts/make_guided_recon_configs.py --models sbtgvn_c8_guide sbtgvn_c8_acs
    python scripts/make_guided_recon_configs.py --guide-accels 1 2 4 --models tgvn_c8
    python scripts/make_guided_recon_configs.py --list-cells
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

ANATOMY = "knee"
ACCELS = (8,)
GUIDE_ACCELS = (1,)
DEFAULT_MODELS = ("lpdsnet", "lggs", "tgvn_c6", "e2evarnet")
# Run namespace. "s4" (2026-11-17) = "s3" with adjust_accel OFF: the masks sample every R-th line
# plus the ACS (effective R ~6.1 at R=8 on the 368-wide knee) instead of widening the spacing to 11
# (effective R 7.7) -- a different sampling problem, so a new set. "s3" = PER-VOLUME normalization
# + eig-0.9 offline maps (2026-11-06; "s2" was the per-contrast fixed scale_fac). A new tag means
# new run directories: the launchers RESUME any run dir that has a checkpoint, so reusing an
# earlier set's would silently continue those runs under the old protocol.
RUN_TAG = "s4"

# ADDED MEASUREMENT NOISE (the protocol is measured k-space + AWGN): training sigma range and the
# fixed validation sigma, per preset. "grid" is the mg grid's (what every run so far used); the
# noise is there to keep the nets from memorising the scans, so "low" keeps a little of it and
# "none" adds nothing (the scanner's own thermal noise stays in the k-space either way). Picked
# with --noise / the launchers' NOISE; a preset other than "grid" appends "_noise-<preset>" to the
# run tag, so its runs never share (or resume) a dir with runs at another noise level.
NOISE_PRESETS = {
    "grid": None,                                     # inherit the grid's training U[0.01, 0.02]
    "low": dict(noise_std=[0.0, 0.01]),
    "vlow": dict(noise_std=[0.0, 0.001]),             # 10x below "low" (2026-11-13: artifacts)
    "none": dict(noise_std=[0.0, 0.0]),
}
NOISE = "vlow"                      # the default since 2026-11-13: U[0, 0.001], user's call
                                    # (was "low", U[0, 0.01], from 2026-11-10); every launcher,
                                    # torch and bigpurple, inherits it unless NOISE is set
# VALIDATION ADDS NO NOISE, whatever the training preset (2026-11-10): the measurement as scanned,
# its own thermal noise only -- the realistic case, and the one the i2sb samplers are judged on
# (the added noise was dragging their val metrics down as training went on, through the sampler
# and the CG step). Nets trained on the grid's U[0.01, 0.02] then see sigma_n = 0 at validation,
# just outside their training range; "low", "vlow" and "none" include it.
VAL_NOISE_STD = 0.0


# SUPPORT-MASKED training and validation (2026-11-25; --support-mask / the launcher's
# SUPPORT_MASK=1): the loss, every val metric and the wandb panel restricted to the anatomy --
# the support of the OFFLINE ESPIRiT maps the reference is made with (organ_mask_source "smaps":
# smaps.abs().sum(0) > 0; the reference is exactly 0 outside it). Without it the whole frame is
# scored, and smaps_check.py measured what that costs: a perfect recon under the operator's online
# maps scores 34.3 dB over the frame (background noise where the reference is 0) but 57.9 dB inside
# the support -- the nets were partly learning to blank the background. The mask is a TRAINING /
# SCORING device only: the nets never see it, and their output outside the support is unconstrained
# (dump_eval and the viewer mask it, as for every run). Its own run tag ("_supp"), so masked runs
# never resume an unmasked run's dir.
SUPPORT_MASK = False


def run_tag():
    tag = RUN_TAG if NOISE == "grid" else f"{RUN_TAG}_noise-{NOISE}"
    return f"{tag}_supp" if SUPPORT_MASK else tag


def _noise_suffix():
    """The noise preset in file names (the bridge tau calibration: the gap includes the noise)."""
    return "" if NOISE == "grid" else f"_noise-{NOISE}"
SPLITS = "config/knee/guided/splits"
# Raw k-space roots per CLUSTER (the CSV pairs are looked up in every root, so the layout does
# not matter). torch: fastMRI's multicoil train + val. bigpurple: the paired multi-contrast knee
# copy at /gpfs/scratch/rl5285/fastmrimutiknee/<split>/multicoil_<split>, reached through the symlink
# ../datasets/fastmri_multiknee (bigpurple/setup_knee_data.sh). IMMAP_CLUSTER picks one; the
# launchers set it. Every other data path (maps, scales, splits) is the same on both clusters.
KNEE_ROOTS = {
    "torch": ["../datasets/fastmri/knee/multicoil_train",
              "../datasets/fastmri/knee/multicoil_val"],
    "bigpurple": [f"../datasets/fastmri_multiknee/{s}/multicoil_{s}"
                  for s in ("train", "val", "test")],
}
CLUSTER = os.environ.get("IMMAP_CLUSTER", "torch")
if CLUSTER not in KNEE_ROOTS:
    raise SystemExit(f"IMMAP_CLUSTER={CLUSTER!r}: expected one of {sorted(KNEE_ROOTS)}")
KSPACE_ROOTS = KNEE_ROOTS[CLUSTER]
# Offline ESPIRiT maps + SENSE images of the PDFS (target) volumes: torch/espirit_knee_pairs.sbatch
# at thresh_eig 0.9 (the 0.95 maps in .../pdfs_espirit_acs32 cut into the anatomy).
PDFS_MAPS = "../datasets/fastmri_preprocessed/knee_coil_combined/pdfs_espirit_acs32_eig0.9"
TARGET = "sense"

# Brownian-bridge temperature for i2sb-TGVN, tau = RMS(x0 - x1)/2 inside the object at the main
# R (written to BOTH i2sb and model.params). Measured 2026-11-05 with
# scripts/calibrate_recon_bridge.py on sbtgvn_R8_g1 (knee PDFS, R=8, measured protocol, 60 train
# slices): RMS 0.0469 -> tau 0.0234; per-slice median 0.043, range [0.027, 0.125]; top-10% tail
# 0.121 -> tau 0.060 (ceiling). Re-measure for another main R. Set to 0.03, a little above the
# gap rule, on the user's call: the measurement noise is real even where coil combination hides
# it in the image, and a slightly wider ladder is the safer side.
# PER-CONTRAST INTENSITY SCALE (2026-11-06): each contrast's raw k-space times the factor that puts
# its pooled FOREGROUND 95th percentile at ~1 (scripts/contrast_histograms.py, notebooks/
# knee_scale_and_espirit.ipynb; train split: PDFS RSS fg p95 6.61e-5 -> 1.51e4, PD 3.42e-4 ->
# 2.92e3). Before, both shared the grid's 5e3, leaving the PDFS target at fg p95 ~0.33 and the PD
# guide at ~1.7. The measurement noise range is NOT rescaled: it is calibrated for [0, 1] images.
# Per-slice fg p95 still spreads ~2x (PDFS) / ~3x (PD) p10->p90, mostly between volumes.
PDFS_SCALE_FAC = 1.5e4
PD_SCALE_FAC = 2.9e3
_OLD_SCALE_FAC = 5e3                # what TAU / TAU_REF below were measured at

# NORMALIZATION (2026-11-06, the current setting): "volume" divides each VOLUME by its own
# foreground p95, per contrast -- the between-volume part is most of the slice-to-slice level
# spread (76% PDFS / 86% PD of the log-variance; within a volume ~15% sd), so after it one noise
# range and one ABSOLUTE bridge tau mean the same on every volume. Statistics from
# scripts/volume_scale_stats.py (VOLUME_SCALES): the TARGET by its ACS-only image's p95 (the
# measurement contains those lines, so a test-time pipeline can compute it), the fully-sampled
# GUIDE by its own full p95. "fixed" = PDFS_SCALE_FAC / PD_SCALE_FAC above (set s2).
NORMALIZATION = "volume"
VOLUME_SCALES = "config/knee/guided/volume_scales.json"
VOLUME_STAT, SIDE_VOLUME_STAT = "acs_p95", "full_p95"

TAU = 0.03 * PDFS_SCALE_FAC / _OLD_SCALE_FAC
# sampling-time CG data consistency (I2SB-Recon, arXiv 2411.14269; sb/i2sb_recon.py): 7 CG
# iterations (the paper's) at lam = 2 (2026-11-25, the user's call: the best FIXED lam found; the
# paper's 7e-5 is a near-hard DC that amplifies noise and hallucinates along the bridge -- a
# time-dependent schedule is the next step). Also the training-time CG of the _cg cells (TRAIN_DC).
# Validation: val/* is WITH it, val/nodc_* the plain sampler on the same noise draws (val cost x2).
# dc_iters 0 turns it off.
I2SB_DC = {"dc_iters": 7, "dc_lam": 2.0}
# Hard support at validation sampling: every x0 prediction is multiplied by the support of the
# OPERATOR's own online ESPIRiT maps at eigenvalue 0.9 -- the offline target's threshold, so the
# recon's background is 0 where the target's is. Test-time computable (the measurement alone).
# support_state also masks the bridge state after every step (off: the net then sees states
# like its training ones).
I2SB_SUPPORT = {"support_thresh": 0.9, "support_state": False}
# VALIDATION of every i2sb cell (2026-11-17, user's call): SINGLE PASS at the top step, t = 999 of
# 1000 (val_step -1), where x_t = 0.999 x1 + 0.001 x0 + a little bridge noise -- in effect the
# net's one-shot E[x0 | x1]: how well it does at the start of the ladder. The full sampler's validation was slow, and its CG step
# (I2SB_DC, kept above for when full_recon comes back) amplifies noise until its parameters are
# tuned. val_nfe / I2SB_DC / I2SB_SUPPORT only act under val_mode "full_recon".
I2SB_VAL = {"val_mode": "single_pass", "val_step": -1, "val_nfe": 20}
# i2sb runs log to their own wandb project (2026-11-17), apart from the one-shot recon cells.
WANDB_PROJECT = "guided_recon"
WANDB_PROJECT_SB = "guided_recon_sb"
# Bridge start (sb/i2sb_recon.py): "adjoint" = zero-filled E^H y (aliased); "acs" = only the
# mask's contiguous centre block, an alias-free low-pass image -- the bridge then deblurs, with
# the guide supplying structure. Its width is the mask's centre (center_frac). Uniform
# masks always sample whole lines, so "acs" keeps the full readout (a centre box cut to
# center_frac * H rows was tried and dropped: ~4% of the samples, far blurrier). Starting points
# are explored after the architecture is settled; tau / tau_ref must be re-calibrated per start.
X1_SOURCE = "adjoint"
# INTENSITY-RELATIVE bridge: slice i runs at tau_i = TAU * s_i / TAU_REF, s_i the RMS of its
# zero-filled image over its Otsu foreground (sb/i2sb_recon.py::bridge_noise_scale) -- slices of
# one volume differ several-fold in intensity, and one absolute tau is near-silent on the bright
# ones. TAU_REF is the MEDIAN s over training slices, so TAU stays the tau of a typical slice.
# Measured 2026-11-05 (calibrate_recon_bridge.py, sbtgvn_R8_g1, 60 train slices): median s =
# 0.1481, range [0.082, 0.306]; the gap rule in these units gives tau 0.0212 (absolute: 0.0234).
# The per-slice GAP spread barely moves under the scaling (std/mean 0.45 -> 0.44): intensity sets
# how visible the noise is, but not how large the aliasing gap is. Re-measure for another main R.
TAU_SCALE = "x1_rms" if NORMALIZATION == "fixed" else "none"   # volume norm: ABSOLUTE tau
TAU_REF = 0.1481 * PDFS_SCALE_FAC / _OLD_SCALE_FAC
# Both scaled by the same factor, so the bridge is UNCHANGED relative to each slice (tau_i =
# TAU * s_i / TAU_REF, s_i scales with the data) and TAU keeps its meaning, the tau of a typical
# slice: 0.03 and 0.1481 at scale_fac 5e3 are 0.09 and 0.4443 here. Re-measure both with
# calibrate_recon_bridge.py once the eig-0.9 SENSE targets exist.
SCHEDULE = dict(kind="brownian", tau=TAU, n_points=1000, beta_max=0.3)

TGVN_SIZE = dict(num_cascades=12, sens_chans=8, sens_pools=4, chans=18, pools=4)

# Sljiva's LGGS grid point (scripts/makeconfigs_longi.jl), models/guided_lpds.py::lggs_defaults(),
# with the PHASE-INVARIANT similarity pidistance, |<q,k>| - 1/2||k||^2. On complex features that
# needs attn_backend "triton" (models/circulant_triton.py): flex scores Re<q,k> only, so flex +
# pidistance is wrong on complex data (the fused-vs-gather self-check refuses it at the first
# forward). Written out rather than imported so this script needs no torch model stack;
# tests/test_guided_recon.py pins it to lggs_defaults(attn_backend="triton").
LGGS_PARAMS = dict(K=30, M=169, C=1, P=7, s=2, Mh=64, window=1, guide_window=15,
                   joint_softmax=True, sim_fun="pidistance", lam0=1e-3, tau0=0.5, theta0=0.0,
                   degrees=0, prox_degrees=1,       # noise-adaptive threshold, constant steps
                   dK=5, nheads=1, init_strategy="semi_orthogonal", is_complex=True,
                   preproc="kspace", attn_backend="triton",
                   # W_theta / W_phi init PINNED to torch's Conv2d default: what every LGGS run
                   # here trained with. Since 2026-11-25 the model default is Sljiva's N(0, 1)
                   # ("randn"; models/prox.py), so without this a fresh run of an existing cell
                   # would silently start differently. The "_qkrandn" cells below take Sljiva's.
                   qk_init="torch")
# Joint LGGS (models/joint_lggs.py) at LGGS's grid point: the same depth, dictionary, attention
# width, thresholds and refresh schedule; the joint window is LGGS's guide window. K0 = 10 of the
# 30 layers are the independent-LPDS warm-up (a third, while both images are still aliased).
JOINT_LGGS_PARAMS = dict(K=30, K0=10, M=169, P=7, s=2, Mh=64, window=15, lam0=1e-3, tau0=0.5,
                         theta0=0.0, degrees=0, prox_degrees=1, dK=5, nheads=1,
                         sim_fun="pidistance", init_strategy="semi_orthogonal",
                         attn_backend="triton", qk_init="torch")    # pinned, as LGGS_PARAMS

# NCSR-LPDS prototype (models/ncsr_lpds.py): LGGS's dictionary, depth, steps and refresh
# schedule; leave-one-out 7x7 self window, 11x11 guide window, beta starting at 1/2. Complex
# attention transforms; the PD guide's keys through their own W_phi^g (separate_guide_w, the
# untied-per-contrast setting that has worked best for LGGS).
# One knee training step, K = 30, A100 80GB (bench_ncsr.py, 2026-12-01; LGGS's is 0.27 s):
#   fused path before 2026-12-01 (two real passes)   1.95 s   52.9 GB
#   one-pass complex kernel (ncsr_lpds.COMPLEX_KERNEL) 1.57 s   30.9 GB   <- this cell
#   + checkpoint_layers                               2.00 s    5.3 GB
# 31 GB fits an L40S (48 GB) and a 40 GB A100, so the cell does not checkpoint; set
# checkpoint_layers=True for a smaller GPU (the same output and gradients, ~27% slower).
# With its training settings (NCSR_SPEED_TRAINING) and the 15-coil operator, a full step was
# 1.38 s against TGVN c6's 0.49 s (scripts/time_guided_nets.py, A100). To meet TGVN's budget
# the cell uses (2026-12-01, both models/ncsr_lpds.py options):
#   value_channels=32      the attention averages a 32-channel projection of the 169-channel
#                          code (W_v) and maps it back (W_o): ~5x cheaper window sums
#   shared_guide_conv      one guide conv A_g for the net: the guide's codes once per forward,
#                          its prediction once per attention refresh (6 of 30 layers)
# Measured (A100, K = 30; compiled, E = identity, bench_ncsr.py): neither 1.34 s, value_channels
# only 0.67 s, shared_guide_conv only 0.95 s, both 0.57 s. Full step with the 15-coil operator
# (time_guided_nets.py): 0.588 s, 19.1 GB, against TGVN c6 0.488 s and LGGS 0.455 s.
NCSR_LPDS_PARAMS = dict(K=30, M=169, C=1, P=7, s=2, Mh=32, nheads=1, window=7, guide_window=11,
                        include_center=False, lam0=1e-3, tau0=0.5, theta0=0.0, beta0=0.5,
                        rho0=1.0, degrees=0, prox_degrees=1, dK=5, preproc="kspace",
                        separate_guide_w=True, checkpoint_layers=False,
                        value_channels=32, shared_guide_conv=True)
NCSR_SPEED_TRAINING = dict(complex_conv="planar", guided_compile=True)

# How LGGS RUNS, not what it is: each changes no parameter and, to fp roundoff, no output or
# gradient (checked against the original triton path beside an fp32 noise floor:
# scripts/bench_lggs_materialize.py). Kept apart from LGGS_PARAMS, which stays Sljiva's grid
# point. Measured on an L40S, knee R8, one training step at K = 30: 739 -> 237 ms, 19.5 -> 12.4
# GB peak (2026-11).
#   triton_materialize  hold each guide window's softmax weights per refresh (circulant_window)
#   planar_state        carry (x, z) as real [re; im] tensors (models/mg_lpds.py)
#   complex_conv        the planar complex conv (models/components.py)
#   guided_compile      torch.compile the glue around the attention (models/compile_glue.py)
LGGS_SPEED_PARAMS = dict(triton_materialize=True)
LGGS_SPEED_TRAINING = dict(planar_state=True, complex_conv="planar", guided_compile=True)

# LGGS AS PUBLISHED (arXiv 2610.22643; notes/lggs_paper_alignment.md): the port's LGGS_PARAMS with
# every paper-alignment switch on, the paper's Table S1 windows, its training recipe, and the
# same speed settings. Not in DEFAULT_MODELS -- adding it there would renumber the launcher's
# array tasks -- so launch it by name: MODELS="lggs_paper" sbatch --array=0 ...
LGGS_PAPER_PARAMS = dict(
    LGGS_PARAMS,
    guide_window=3,                 # Table S1: W_g = 3 (the port: 15)
    dK=1,                           # Gamma formed afresh in every layer (Sec. II-C, III-C)
    adj_blend=False,                # ... and not blended with the previous one
    self_sim_fun="distance",        # S_zz plain distance (Eqs. 7, 15); guide stays pidistance
    similarity_scale="none",        # no learned temperature rho on q, k
    z_init="zero",                  # z(0) = 0, K full sweeps (Eq. 13)
    guide_mean="joint",             # mu_w over all N_g guide slices (Appendix B)
)
LGGS_PAPER_DATA = dict(guide_slices=3)          # N_g = 3 slices centred on the target (III-E)

# THE OPTIMISATION RECIPE -- ONE SWITCH, THE SAME FOR EVERY CELL, so the comparison stays fair:
#   "grid"    the mg grid's values: Adam at the grid's lpdsnet LR (5e-4) for EVERY cell, cosine
#             to 1e-6, clip 0.05. IN FORCE. (Until 2026-11-17 LGGS inherited its mggrouplpds
#             template's 2e-4 instead -- the one cell out of line.)
#   "sljiva"  Sljiva's config/train.yaml, the recipe of its LGGS runs and the paper: cosine
#             4e-4 -> 2e-6 over 3e5 steps, warmup 0, global-norm clip 1 (torch's
#             clip_grad_norm_ is the same rule).
# TODO(next sweep): switch to "sljiva" -- for ALL cells at once, never for some.
TRAIN_RECIPE = "grid"
SLJIVA_RECIPE = dict(lr=4e-4, eta_min=2e-6, clip_grad=1.0)

MODELS = {
    "tgvn": dict(task="recon", guided=True, grid_base="varnet", pad_multiple=1,
                 model=dict(type="TGVN", params=dict(guided=True, cond_sigma=True,
                                                     use_smaps=True, **TGVN_SIZE))),
    "sbtgvn": dict(task="i2sb_recon", guided=True, grid_base="varnet", pad_multiple=1,
                   model=dict(type="BridgeTGVN", params=dict(guided=True, cond_sigma=True,
                                                             **TGVN_SIZE, **SCHEDULE))),
    "lpdsnet": dict(task="recon", guided=False, grid_base="lpdsnet", pad_multiple=None,
                    model=None),                       # the grid's lpdsnet model block
    # THE PUBLISHED E2E-VarNet (fastMRI's, models/e2evarnet; added 2026-11-25), a second unguided
    # baseline next to LPDSNet: the grid's varnet cell unchanged -- 12 cascades, chans 18, its OWN
    # sensitivity network calibrated on the mask's ACS (it never reads the operator's online maps),
    # RSS magnitude out, no noise-level input. Against the PDFS SENSE target that is a fair
    # magnitude comparison (unit-norm maps: RSS = |x| on the support). Not varnet_img below, which
    # is TGVN with its guide off: the operator's maps and a sigma plane, i.e. TGVN's own control.
    "e2evarnet": dict(task="recon", guided=False, grid_base="varnet", pad_multiple=1,
                      model=None),                     # the grid's varnet model block
    # E2E-VarNet ON THE OPERATOR'S MAPS (2026-11-25): the same net (12 cascades, chans 18), its
    # sensitivity network removed, the cascades run on the online ESPIRiT maps every other net
    # here gets (use_smaps), and the output SENSE-combined with them -- complex, as the unrolled
    # nets' (output "sense"). The like-for-like unguided baseline: the same maps and output as
    # LPDSNet / LGGS / TGVN, so the comparison is about the reconstruction alone. e2evarnet above
    # stays the published configuration.
    "e2evarnet_maps": dict(task="recon", guided=False, grid_base="varnet", pad_multiple=1,
                           model=None, model_params=dict(use_smaps=True, output="sense"),
                           model_comment="fastMRI E2E-VarNet on the operator's coil maps "
                                         "(online ESPIRiT; no sensitivity network), SENSE-"
                                         "combined complex output."),
    # ... and the same supplied maps with the RSS output (2026-11-30): e2evarnet differs from
    # this ONLY in where the maps come from, e2evarnet_maps only in the output -- so the pair
    # separates "own vs supplied maps" from "RSS vs SENSE output" (RSS keeps the coil-noise bias).
    "e2evarnet_maps_rss": dict(task="recon", guided=False, grid_base="varnet", pad_multiple=1,
                               model=None, model_params=dict(use_smaps=True, output="rss"),
                               model_comment="fastMRI E2E-VarNet on the operator's coil maps "
                                             "(online ESPIRiT; no sensitivity network), RSS "
                                             "magnitude output."),
    "varnet_img": dict(task="recon", guided=False, grid_base="varnet", pad_multiple=1,
                       model=dict(type="TGVN", params=dict(guided=False, cond_sigma=True,
                                                           use_smaps=True, **TGVN_SIZE))),
    "lggs": dict(task="recon", guided=True, grid_base="mggrouplpds", pad_multiple=2,
                 model=dict(type="LGGS", params=LGGS_PARAMS),
                 speed=dict(params=LGGS_SPEED_PARAMS, training=LGGS_SPEED_TRAINING)),
    # THE CONTROL for every guided LGGS cell: the same net and data, trained with its guide
    # switched off (LGGSNet(guided=False): self-only prox). LGGS minus this is what the GUIDE buys;
    # this minus lpdsnet is what LGGS's channel-grouped threshold (and its noise adaptation) buys
    # without any guide -- lpdsnet differs in both, so it is not this control.
    "lggs_noguide": dict(task="recon", guided=False, grid_base="mggrouplpds", pad_multiple=2,
                         model=dict(type="LGGS", params=dict(LGGS_PARAMS, guided=False)),
                         speed=dict(params=LGGS_SPEED_PARAMS, training=LGGS_SPEED_TRAINING)),
    "lggs_paper": dict(task="recon", guided=True, grid_base="mggrouplpds", pad_multiple=2,
                       model=dict(type="LGGS", params=LGGS_PAPER_PARAMS),
                       speed=dict(params=LGGS_SPEED_PARAMS, training=LGGS_SPEED_TRAINING),
                       data=LGGS_PAPER_DATA),
    # MULTICONTRAST LGGS without an extra network: the knee LGGS cell, with the PD guide given its
    # own feature space (models/guided_lpds.py; each starts equal to plain LGGS)
    #   lggs_guide_w     its own W_phi^g, W_alpha^g in the prox (guide keys and energy)
    #   lggs_guide_conv  its own analysis conv A_g in every layer (v = A_g w)
    "lggs_guide_w": dict(task="recon", guided=True, grid_base="mggrouplpds", pad_multiple=2,
                         model=dict(type="LGGS",
                                    params=dict(LGGS_PARAMS, separate_guide_w=True)),
                         speed=dict(params=LGGS_SPEED_PARAMS, training=LGGS_SPEED_TRAINING)),
    "lggs_guide_conv": dict(task="recon", guided=True, grid_base="mggrouplpds", pad_multiple=2,
                            model=dict(type="LGGS",
                                       params=dict(LGGS_PARAMS, separate_guide_conv=True)),
                            speed=dict(params=LGGS_SPEED_PARAMS,
                                       training=LGGS_SPEED_TRAINING)),
    # BOTH: the guide's own analysis conv A_g (per layer) AND its own W_phi^g, W_alpha^g in the
    # prox (tied across layers) -- its own dictionary to map PD into features comparable with
    # the PDFS target's, and its own keys / energy weights on top. The two compose: A_g w feeds
    # the guide W's (models/guided_prox.py::ProjectedGuide).
    "lggs_guide_wconv": dict(task="recon", guided=True, grid_base="mggrouplpds", pad_multiple=2,
                             model=dict(type="LGGS",
                                        params=dict(LGGS_PARAMS, separate_guide_w=True,
                                                    separate_guide_conv=True)),
                             speed=dict(params=LGGS_SPEED_PARAMS,
                                        training=LGGS_SPEED_TRAINING)),
    # TRUST-GUIDED CODES (2026-11-17; models/guided_lpds.py, trust_codes): the knee LGGS cell whose
    # guide codes come from x + P'_delta (w - x), TGVN's ambiguous-space projector -- the target's
    # own estimate where its data constrain it, the guide where they do not. One learned delta
    # (init 0.1, TGVN's); no transfer net. Meant for an ACCELERATED guide (torch/guide_accel_knee.sbatch).
    "lggs_trust": dict(task="recon", guided=True, grid_base="mggrouplpds", pad_multiple=2,
                       model=dict(type="LGGS", params=dict(LGGS_PARAMS, trust_codes=True)),
                       speed=dict(params=LGGS_SPEED_PARAMS, training=LGGS_SPEED_TRAINING)),
    # JOINT LGGS (2026-11-17; models/joint_lggs.py): target and guide reconstructed together from
    # EQUALLY accelerated scans -- per-contrast dictionaries, one group threshold on both images'
    # codes, after K0 independent-LPDS warm-up layers. LGGS's grid point otherwise (its guide
    # window is the joint window). Run with an accelerated guide: torch/joint_lggs_knee.sbatch.
    # Its own loop (task "joint_recon", training/joint_recon.py) supervises the guide too:
    # loss = l(target) + guide_loss_weight * l(guide), the guide against its fully-sampled scan.
    "joint_lggs": dict(task="joint_recon", guided=True, grid_base="mggrouplpds", pad_multiple=2,
                       model=dict(type="JointLGGS", params=JOINT_LGGS_PARAMS),
                       training=dict(guide_loss_weight=1.0)),
    # NCSR-LPDS (2026-11-23, PROTOTYPE; models/ncsr_lpds.py): LPDS whose prior centres each code
    # on a complex attention average of its own neighbours and the PD guide's codes,
    # ||(I - beta Gamma_zz) A x - beta Gamma_zw A_g w||_1 -- the guide predicts code VALUES
    # (phase-transported) where LGGS pools ENERGIES. LGGS's dictionary and depth; a narrower
    # attention (Mh 32) and guide window (11) because the prototype gathers offset by offset.
    # Not in DEFAULT_MODELS: launch by name.
    # Speed (2026-12-01): the one-pass complex window kernel, the compiled glue between it and
    # the convs (ncsr_lpds.py COMPILED GLUE) and the planar complex conv -- none changes a
    # parameter or, beyond fp roundoff, an output.
    "ncsr_lpds": dict(task="recon", guided=True, grid_base="mggrouplpds", pad_multiple=2,
                      model=dict(type="NCSRLPDS", params=NCSR_LPDS_PARAMS),
                      speed=dict(training=NCSR_SPEED_TRAINING)),
}

# NCSR-LPDS WITH AN ACS-CALIBRATED SECOND GUIDE (2026-12-03): the ncsr_lpds cell, plus the PD guide
# carried into the PDFS contrast by a FROZEN transfer net (models/contrast_transfer.py,
# scripts/acs_transfer.py) that sees the guide and this measurement's own ACS (x_acs, w_acs).
# Its output is APPENDED as a second guide (models/ncsr_lpds.py acs_guide): the joint softmax
# weighs self, PD and transferred windows per location, so the net never has to trust the
# transfer. The transfer's run dir sits next to the NCSR run (same run tag); ACS_TRANSFER_NETS
# pins its build params (the model reads the checkpoint's own when the file exists).
ACS_TRANSFER_NETS = {
    # act_base: the 0.5M local-affine net, ratio start sigma 2 / eps 0.01, whole-image scales
    # (norm "image"); val NRMSE 0.241 in the anatomy, code R2 .960/.919/.940 (layers 0/15/29)
    "act_base": dict(arch="affine", width=32, levels=3, down=4, hr_width=32, hr_depth=4,
                     sigma=2.0, eps=0.01),
}
MODELS["ncsr_lpds_act"] = dict(MODELS["ncsr_lpds"], acs_transfer="act_base")

# GUIDE-SPLIT (2026-12-03; models/guide_split.py, notes/guide_split_objective.md): x's codes and
# the guide's codes both explained by a shared latent s plus sparse residuals,
#   lam_t ||A_t x - K_t s||_1 + lam_g ||A_g w - K_g s||_1 + R(s).
# LPDSNet's depth, dictionary, steps and thresholds (K 30, M = Ms 169, P 7, s 2, lam 1e-3, tau .5,
# theta 0); lam_g starts 10x lam_t (lean on the guide first). K_t, K_g: a 1x1 attention (a
# per-pixel, per-head sigmoid gate between the contrast's code and the latent, on a learned 1x1
# map); R(s): LGGS's guided group threshold on the latent, its guide window over the guide
# projected into the latent, its W's tied across layers -- LGGS's attention settings.
# "_cal": K_t also carries the scan's own PD -> PDFS ratio gain fitted on the ACS (local_gain,
# sigma 2 / eps 0.01 as the ratio transfer of scripts/acs_transfer.py step 0). Launch by name.
GUIDE_SPLIT_PARAMS = dict(K=30, M=169, Ms=169, P=7, s=2, lam_t0=1e-3, lam_g0=1e-2, lam_s0=1e-3,
                          tau0=0.5, tau_s0=0.5, theta0=0.0, degrees=0, prox_degrees=1,
                          k_Mh=32, k_heads=1, Mh=64, window=1, guide_window=15,
                          joint_softmax=True, sim_fun="pidistance", dK=5, nheads=1,
                          init_strategy="semi_orthogonal", attn_backend="triton",
                          triton_materialize=True, qk_init="torch", preproc="kspace",
                          # the gates rebuilt every dK layers, one set of gate weights for the
                          # net (LGGS's adjacency schedule): 1.48x -> 1.22x LGGS per step (ms32)
                          gate_dK=5)
GUIDE_SPLIT_CAL = dict(sigma=2.0, eps=0.01)
# CUDA GRAPHS (2026-12-09, training/cuda_graphs.py): GuideSplit is launch-bound (~22k kernels a
# step, the GPU idle half the step), so the step's forward + loss + backward + clip is replayed
# from one graph per input shape. g4 joint cell, network step: L40S 0.75 -> 0.43 s, A100 0.81 ->
# 0.43 s, same losses and gradients to eager's own roundoff. Every guide_split* cell inherits it.
GUIDE_SPLIT_SPEED_TRAINING = dict(LGGS_SPEED_TRAINING, cuda_graphs=True)
MODELS["guide_split"] = dict(task="recon", guided=True, grid_base="mggrouplpds", pad_multiple=2,
                             model=dict(type="GuideSplit", params=GUIDE_SPLIT_PARAMS),
                             # LGGS's speed settings (2026-12-03: the planar state and the
                             # compiled glue, models/guide_split.py PLANAR STATE), + CUDA graphs
                             speed=dict(training=GUIDE_SPLIT_SPEED_TRAINING))
MODELS["guide_split_cal"] = dict(MODELS["guide_split"], acs_cal=GUIDE_SPLIT_CAL)
# LOW-RANK LATENT (2026-12-03): the latent at Ms channels -- LGGS's own trick (its attention and
# pooling run in an Mh = 64 projection; NCSR-LPDS's value bottleneck is Mv = 32). K expands Ms -> M
# (W_beta^T's role), Kh compresses (W_alpha's), semi-orthogonal at init; the gate keys on s itself;
# R(s) attends at min(Mh, Ms). The full-rank cells above cost ~4.5x LGGS per training step.
for _ms in (64, 32):
    MODELS[f"guide_split_ms{_ms}"] = dict(MODELS["guide_split"], model=dict(
        type="GuideSplit", params=dict(GUIDE_SPLIT_PARAMS, Ms=_ms, k_Mh=None)))
    MODELS[f"guide_split_ms{_ms}_cal"] = dict(MODELS[f"guide_split_ms{_ms}"],
                                              acs_cal=GUIDE_SPLIT_CAL)

# Depth sweep for TGVN under the reduced budget: width held at E2E-VarNet's (chans 18,
# sens_chans 8 -- the grid's varnet cell), cascades cut. Per forward at knee R8 with a
# fully-sampled guide, one cascade costs ~64 GFLOP (two 18-chan U-Nets + the CG trust projector),
# so 10 / 8 / 6 cascades are ~640 / 511 / 383 GFLOP against LGGS's ~677 (12: ~768).
TGVN_CASCADE_SWEEP = (12, 10, 8, 6)
for _n in TGVN_CASCADE_SWEEP:
    MODELS[f"tgvn_c{_n}"] = dict(
        task="recon", guided=True, grid_base="varnet", pad_multiple=1,
        model=dict(type="TGVN", params=dict(guided=True, cond_sigma=True, use_smaps=True,
                                            **dict(TGVN_SIZE, num_cascades=_n))))

# TGVN WITH ITS OWN COIL MAPS (2026-11-25): tgvn_c6 with map estimation ON -- upstream's
# SensitivityModel calibrated on the mask's ACS, as the paper's TGVN_1S; the guide is coil-combined
# with those estimated maps, and the output is the MAGNITUDE (estimated maps share no phase reference
# with the target). The estimated-map twin of e2evarnet (the grid's E2E-VarNet, its own maps too).
# Both are scored against the offline-SENSE magnitude like every cell, a convention their RSS-like
# output does not share (smaps_check.py: the fully-sampled RSS scores 28.6 dB inside the anatomy).
MODELS["tgvn_c6_ownmaps"] = dict(
    MODELS["tgvn_c6"], model=dict(MODELS["tgvn_c6"]["model"], params=dict(
        MODELS["tgvn_c6"]["model"]["params"], use_smaps=False, output="magnitude")))

# FULL-SIZE TGVN (2026-12-08): tgvn_c6_ownmaps at the published knee size -- 14 cascades,
# 21 chans (upstream slurm_files: main_fastmri.py --num-casc 14 --num-chans 21; sens net 8 chans,
# 4 pools, their default), ~94M parameters against tgvn_c6's 29.9M and ~3.2x its compute per step.
# Its own coil maps (no "_ownmaps" in the name: estimating them is TGVN's default, TGVN_1S).
# Trained under THIS protocol (vlow AWGN, offline-SENSE target, magnitude loss, the grid's schedule),
# not upstream's recipe, so it is the like-for-like ceiling for GuideSplit (2.8M) at R8 g1.
#     MODELS="tgvn_full" SUPPORT_MASK=1 sbatch --export=ALL bigpurple/guided_recon_knee.sbatch
# COMPILED CASCADES (2026-12-11, the user; models/tgvn/adapter.py SPEED): each cascade
# torch.compile'd, one static graph per knee width. A step is glue-bound, not compute-bound:
# A100 1468 -> 694 ms (2.12x), L40S 2256 -> 1377 ms (1.64x), peak memory 38 -> 28 GiB, outputs as
# eager's to 4e-6 (TF32 off). ~80 s of compiling per new width on an A100. The running g1 run was
# switched mid-run (its run-dir config); the state dict is unchanged, so it resumed as is.
TGVN_FULL_SIZE = dict(TGVN_SIZE, num_cascades=14, chans=21)
MODELS["tgvn_full"] = dict(
    MODELS["tgvn_c6_ownmaps"], model=dict(MODELS["tgvn_c6_ownmaps"]["model"], params=dict(
        MODELS["tgvn_c6_ownmaps"]["model"]["params"], **TGVN_FULL_SIZE,
        compile_cascades=True)))

# SSDU LOSS (2026-11-23; training/ssdu.py, training.kspace_loss): the same three nets trained
# without an image-domain loss -- each step the acquired k-space is split into input points and
# held-out points, and the loss is SSDU's normalized l1 + l2 on the held-out multicoil k-space
# through the operator's maps. Tests whether the horizontal streaks come from an image loss
# rewarding the reference's (correlated) noise. Validation, the best-val checkpoint and every
# metric stay image-domain, on all acquired lines.
# 2026-11-24: the split is SSDU's own -- 2D k-space points (it was whole lines), Gaussian
# selection, rho 0.2 of |Omega| (was 0.4 of the non-ACS lines), a centre block of 0.32/R of each
# dimension kept in the input (was the whole ACS run) -- and validation scores the recon on the
# reference maps' support (infer_on_support).
# LGGS here is lggs_guide_w (the guide's own W_phi^g, W_alpha^g). By name: MODELS="... _ssdu".
SSDU_TRAINING = dict(kspace_loss="ssdu", ssdu_rho=0.2, ssdu_split_mode="points",
                     ssdu_selection="gaussian", ssdu_center_scale=0.32, infer_on_support=True)
# TGVN's cells return the MAGNITUDE (upstream's output), which a k-space loss cannot score: its
# SSDU cell returns the complex image instead (output="complex", which needs the known maps it
# already uses). So tgvn_c6_ssdu differs from tgvn_c6 in the output too, not only the loss.
# THE W_theta / W_phi INIT A/B (2026-11-25): lggs and lggs_guide_w unchanged except for Sljiva's
# init of the similarity transforms -- N(0, 1) entries ("randn"; models/prox.py), ~20x the scale
# the existing runs started from (torch's Conv2d default, pinned in LGGS_PARAMS). At that scale,
# with W_phi = W_theta, the self branch scores its maximum at every pixel, so a guide whose codes
# differ from the target's (PD vs PDFS) starts with ~no attention mass: this pair tests whether the
# guide still turns on. Their own names, so they never resume the old-init runs' directories:
#     MODELS="lggs_qkrandn lggs_guide_w_qkrandn" sbatch --array=0-1 --export=ALL torch/guided_recon_knee.sbatch
# lggs_guide_conv_qkrandn (2026-11-30): the guide's OWN analysis conv A_g in every layer (v = A_g w),
# the similarity / energy W's SHARED with the target -- the hypothesis that PD and PDFS share a
# latent space worth group-sparsifying once each contrast has its own dictionary into it: A_g maps
# PD into codes the target's W_theta / W_phi / W_alpha compare directly. Sljiva's init, as the other
# _qkrandn cells.
for _base in ("lggs", "lggs_guide_w", "lggs_guide_conv"):
    MODELS[f"{_base}_qkrandn"] = dict(
        MODELS[_base], model=dict(MODELS[_base]["model"], params=dict(
            MODELS[_base]["model"]["params"], qk_init="randn")))
# RICHER GUIDE KEY MAPS (2026-12-03): lggs_guide_w_qkrandn with the guide's own key map W_phi^g
# (169 -> 64 codes) grown past the 1x1, the cheapest way to let PD reach the PDFS target's key
# space without a contrast-transfer net (models/guided_prox.py::GuideKeyNet). Each starts exactly
# as lggs_guide_w_qkrandn; the image's own W_phi and everything else are unchanged:
#   lggs_gkey_conv3     W_phi^g a 3x3 conv (~97k; the 1x1's weights at its centre tap)
#   lggs_gkey_conv3x2   the 1x1 + a 3x3 -> complex soft threshold -> 3x3 branch (~0.15M)
#   lggs_gkey_unet      the 1x1 + a small complex UNet branch (width 32: ~0.43M, under LGGS's ~1M)
#     MODELS="lggs_gkey_conv3 lggs_gkey_conv3x2 lggs_gkey_unet" SUPPORT_MASK=1 \
#         sbatch --array=0-2 --export=ALL torch/guided_recon_knee.sbatch
# LGGS AT DUALCDL'S PRIOR SETTINGS (2026-12-03): the LGGS-LPDSNet arm of the DualCDL repo's TGVN
# comparison (code/mri/train_mc.py lpds_lggs, one fully sampled guide; models.Unrolled / group.py
# defaults), on OUR protocol (data, masks, noise, loss, optimizer, steps, thresholds' noise model):
#   guide_window 3           their 3 x 3 guide window (ours 15)
#   Mh 16                    their GROUPCDL_MH: 16 group channels, keys as wide (ours 64)
#   dK 1, adj_blend off      the similarity rebuilt in every layer, not blended
#   qk_init "torch"          W_theta = W_phi ~ U(+-1/sqrt(M)): their GroupCDL init, torch's default
#   init_strategy            "spectral_norm": W_alpha ~ U[0, 1) over its spectral norm, W_beta =
#                            W_alpha (GroupCDL's init; ours semi-orthogonal)
#   temperature              already theirs: one rho per layer and key channel, from 1, >= 0.1,
#                            noise-independent (rho_degrees 0)
#   theta                    theirs: one constant per layer, from 1 (Condat-Vu; ours 0), kept in
#                            [0, 1] (our projection already); the primal step 0.5 is the same
#   anchor 0.25              xi~ = max(xi, 0.25 |z|) (models/prox.py)
#   complex_proj             W_theta, W_phi, W_alpha complex-linear, imaginary parts from 0 (their
#                            cproj); W_beta real
#   filters                  their init: iid complex Gaussian A, B = A^H, ||A|| = 1 (ours already), then
#                            A zero-mean over its taps, kept so after every step (zero_mean_analysis;
#                            their a_moments 0); B free
#   shared guide W's         no separate_guide_w, as theirs
# NOT mirrored: their noise-adaptive pieces (thresholds t1 x a learned noise field, started at 4 noise
# floors) and the primal step's cap at 2. About 30x less guide attention than lggs (9 vs 225
# candidates, 16 vs 64 key channels), refreshed 5x as often.
#     MODELS=lggs_dualcdl SUPPORT_MASK=1 sbatch --array=0 --export=ALL bigpurple/guided_recon_knee.sbatch
# ONLINE ESPIRiT, FAST (2026-12-04; DualCDL's route, physics/smaps.py espirit(method="fast",
# subspace="gram"); notes/dualcdl_borrowables.md): G from the kernels' lags, the top eigenpair by
# 12 repeated squarings, the calibration subspace from the float64 A^H A on the CPU. On an L40S
# 36 ms per slice against 93 (the batched eigh), 1.5 GB against 3.4, and as close to a float64
# reference (max 1.4e-3 inside the object; scripts/bench_vs_dualcdl.py espirit). Every newly
# generated config gets it; a run resumes from its own saved config, so running cells keep theirs.
ESPIRIT_SPEED = dict(espirit_method="fast", espirit_subspace="gram")
# THE ONLINE MAPS' SINGULAR-VALUE CUT (2026-12-11, the user): ESPIRiT's row-space threshold for the
# online maps, 0.02 (was physics/smaps.py's 0.05). The online calibration is small (the R8 mask's
# ~15 centre lines x 32 readout rows, kernel 4) and 0.05 dropped real coil information: against the
# offline maps, 0.02 cut the SENSE error floor in the foreground 1.4-3x (PDFS worst slice 0.40% ->
# 0.13% NRMSE, PD 0.23% -> 0.08%) and the coil-map magnitude error ~40%
# (scripts/smaps_offline_online_acs48.py). A cell's own online_smaps_kws can still override it.
ONLINE_ESPIRIT_ROWSPACE = 0.02
# TRIM THE DEAD END OF THE UNROLLING (2026-12-11, the user): an unrolled primal-dual net's output is
# its last primal step, so the last sweep's dual / latent steps (and, GuideSplit, the second-to-
# last's z_s and z_g) feed nothing, and a cold-start layer 0 never takes its primal step. trim_dead
# skips those steps and makes their parameters buffers (the output and gradients unchanged, the
# checkpoint keys too: tests/test_trim_dead.py). On for every new GuideSplit, LGGS, JointLGGS and
# plain-LPDS config; a RESUMED run keeps the config.json it started with (bigpurple/guided_i2sb_knee.sbatch),
# so nothing running changes. Found with scripts/dead_param_scan.py.
TRIM_DEAD = True
TRIM_DEAD_TYPES = ("GuideSplit", "LGGS", "MGLPDSNet", "JointLGGS")

# THE DEFAULT PRIOR SETTINGS (the user, 2026-12-05): every NEW LGGS / guide-split cell starts from
# DUALCDL_LGGS -- 3x3 guide windows, Mh 16, the adjacency rebuilt every layer (dK 1, unblended),
# complex-linear W_theta / W_phi / W_alpha (complex_proj), the anchor 0.25, zero-mean analysis
# filters, spectral-norm init, theta0 1 -- i.e. derive from lggs_dualcdl or guide_split_ms32_dualcdl
# (or set these keys explicitly). The older cells (lggs, guide_split, guide_split_ms32, ...) keep
# their settings so their names still mean their finished runs; their configs leave some of these
# keys to the model constructors' defaults, which is why those defaults are NOT changed.
DUALCDL_LGGS = dict(guide_window=3, Mh=16, dK=1, adj_blend=False, qk_init="torch",
                    init_strategy="spectral_norm", theta0=1.0, anchor=0.25, complex_proj=True,
                    zero_mean_analysis=True)
MODELS["lggs_dualcdl"] = dict(MODELS["lggs"], model=dict(MODELS["lggs"]["model"], params=dict(
    LGGS_PARAMS, **DUALCDL_LGGS)))
# GUIDE-SPLIT AT THE DUALCDL PRIOR SETTINGS (2026-12-04; the user: lggs_dualcdl's settings are the
# new LGGS defaults, and the _cal variants perform worse, so none here). guide_split_ms32 with
# DUALCDL_LGGS (lggs_dualcdl, above) on R(s), the guided group threshold on the latent: guide window
# 3, Mh 16 (min(Mh, Ms)), dK 1 unblended, GroupCDL's W_alpha / W_beta init, anchor 0.25,
# complex-linear W_theta / W_phi / W_alpha; theta0 1 (GuideSplit's one theta, over the image and the
# latent alike); zero-mean A_t, A_g. The gates (Gate1x1, gate_dK 5) have no DualCDL counterpart and
# stay as guide_split_ms32's.
#     MODELS=guide_split_ms32_dualcdl SUPPORT_MASK=1 sbatch --array=0 --export=ALL bigpurple/guided_recon_knee.sbatch
MODELS["guide_split_ms32_dualcdl"] = dict(MODELS["guide_split_ms32"], model=dict(
    type="GuideSplit", params=dict(MODELS["guide_split_ms32"]["model"]["params"],
                                   **DUALCDL_LGGS)))
# GUIDE-SPLIT, DIRECT (2026-12-04): no 1x1 K maps -- A_t and A_g analyse straight into one shared
# 64-channel latent (M = Ms = 64, direct=True), K s = a (.) s with the gate kept: coupled dictionary
# learning, one code and two dictionaries, the gate the only per-pixel departure from the guide.
# A_g tied across layers (tie_A_g), so A_g w is formed once per forward. Otherwise
# guide_split_ms32_dualcdl. The speed case: the two residual duals at 64 channels, not 169, and
# no M <-> Ms maps (~1.6x faster per layer, projected from the L40S per-layer profile). If it
# loses accuracy, an Ms ablation (direct at other widths) is the follow-up.
# WIDTHS (2026-12-04): direct at 64, 121 (11^2) and 169 (LPDSNet's M) -- what the shared code's
# width buys once the K maps are gone; at 169 the duals are as wide as ms32_dualcdl's.
#     MODELS="guide_split_direct64 guide_split_direct121 guide_split_direct169" SUPPORT_MASK=1 \
#         sbatch --array=0-2 --export=ALL bigpurple/guided_recon_knee.sbatch
# RESULT (2026-12-05): every direct width trains far below ms32_dualcdl -- the K maps (the 1x1
# conv between the latent and each contrast's codes) matter; runs cancelled.
GUIDE_SPLIT_DIRECT_WIDTHS = (64, 121, 169)
for _m in GUIDE_SPLIT_DIRECT_WIDTHS:
    MODELS[f"guide_split_direct{_m}"] = dict(MODELS["guide_split_ms32_dualcdl"], model=dict(
        type="GuideSplit", params=dict(MODELS["guide_split_ms32_dualcdl"]["model"]["params"],
                                       M=_m, Ms=_m, direct=True, tie_A_g=True)))
# GATES REBUILT EVERY LAYER (2026-12-05): gate_dK 1 -- the gates formed afresh at every sweep from
# that sweep's x, A_g g and s (DualCDL's dK 1, for K's gates), their weights still tied across
# layers, so the cell differs from its base ONLY in how often the gates are rebuilt. Timed at the
# untied every-layer gate's ~1.49x LGGS (vs 1.22x at gate_dK 5).
#     MODELS="guide_split_ms32_gate1 guide_split_ms32_dualcdl_gate1" SUPPORT_MASK=1 \
#         sbatch --array=0-1 --export=ALL bigpurple/guided_recon_knee.sbatch
for _b in ("guide_split_ms32", "guide_split_ms32_dualcdl"):
    MODELS[f"{_b}_gate1"] = dict(MODELS[_b], model=dict(
        type="GuideSplit", params=dict(MODELS[_b]["model"]["params"], gate_dK=1)))
# JOINT GUIDE-SPLIT (2026-12-05): the guide reconstructed too, from its OWN undersampled k-space
# (joint=True: g a primal with its data term 1/2 ||E_g g - y_g||^2; E_g the target's coil maps on
# the guide's lines), both images supervised (task "joint_recon": l(x) + guide_loss_weight l(g),
# the guide against its fully-sampled scan). guide_split_ms32_dualcdl_gate1 otherwise (gates
# rebuilt every layer). Meant for an ACCELERATED guide (--guide-accels 2 4 ...): its guided
# counterpart is guide_split_ms32_dualcdl_gate1 at the same guide_R, fed the zero-filled guide,
# and TGVN's is tgvn_c6_ownmaps (the g1 reference on this protocol).
#     MODELS="tgvn_c6_ownmaps guide_split_ms32_dualcdl_gate1 guide_split_joint" GUIDE_ACCELS="2 4" \
#         SUPPORT_MASK=1 sbatch --array=0-5 --export=ALL bigpurple/guided_recon_knee.sbatch
_GS_JOINT_BASE = MODELS["guide_split_ms32_dualcdl_gate1"]
MODELS["guide_split_joint"] = dict(
    _GS_JOINT_BASE, task="joint_recon",
    model=dict(type="GuideSplit", params=dict(_GS_JOINT_BASE["model"]["params"], joint=True)),
    training=dict(_GS_JOINT_BASE.get("training") or {}, guide_loss_weight=1.0))
# SYMMETRIC JOINT GUIDE-SPLIT (2026-12-05): in joint recon both images are degraded, so the guide
# alone should not key the latent's group threshold. sym_keys: R(s) pools over TWO guide-window
# branches (3x3, the DualCDL settings), keyed on the target (Wh_t A_t x) and on the guide
# (Wh_g A_g g), under one joint softmax, and s starts at a learned per-channel combination of the
# two projections (s0_mix, 1/2 each at init), not the zero-filled guide's alone. The residual clips
# stay plain (they hold what the other contrast does not explain). guide_split_joint otherwise.
#     MODELS="guide_split_joint_sym" GUIDE_ACCELS="2 4" SUPPORT_MASK=1 \
#         sbatch --array=0-1 --export=ALL bigpurple/guided_recon_knee.sbatch
MODELS["guide_split_joint_sym"] = dict(MODELS["guide_split_joint"], model=dict(
    type="GuideSplit", params=dict(MODELS["guide_split_joint"]["model"]["params"],
                                   sym_keys=True)))
# THE GUIDE WITH ITS OWN ACS AND MAPS (2026-12-05). The no-ACS guide runs above showed bright spots
# in the joint guide recon: the target's maps (PDFS ACS) cannot represent 1.5-15% of the PD scan's
# coil energy, and the undersampled guide folds it inside the anatomy (training/joint_recon.py).
# The protocol from here: the accelerated guide keeps a GUIDE_ACS_LINES centre block (the target's
# 4% of 368, 15 lines; R counts the outer lines only, as the target's), joint recons calibrate the
# guide's own online maps on it (guide_smaps "online"), and R_g 4 and 6 (R_g 2 left almost nothing
# to reconstruct). TGVN is upstream's method as published -- the side scan reduced with the main
# scan's maps -- on the same guide sampling.
# guide_split_joint_sym_glogit: guide_split_joint_sym plus R(s)'s per-layer guide logits
# (guide_logit0 -4 rising to 0 over the first K // 3 = 10 layers: the self entry dominant while
# both images are aliased; models/guide_split.py GUIDE LOGITS).
#     MODELS="tgvn_c6_ownmaps_gacs guide_split_joint_sym_glogit_gacs" GUIDE_ACCELS="4 6" #         SUPPORT_MASK=1 sbatch --array=0-3 --export=ALL bigpurple/guided_recon_knee.sbatch
GUIDE_ACS_LINES = 15
MODELS["guide_split_joint_sym_glogit"] = dict(MODELS["guide_split_joint_sym"], model=dict(
    type="GuideSplit", params=dict(MODELS["guide_split_joint_sym"]["model"]["params"],
                                   guide_logit0=-4.0)))
for _b in ("tgvn_c6_ownmaps", "guide_split_joint_sym", "guide_split_joint_sym_glogit"):
    MODELS[f"{_b}_gacs"] = dict(MODELS[_b], guide_acs=True)
# The full-size TGVN (tgvn_full, 94M) on the same accelerated-guide protocol (2026-12-11, the user):
# the ceiling at R8 g4 / g8, as tgvn_full is at g1 (compiled cascades too). On A100s: TGVN runs
# ~2x faster there than on an L40S.
#     MODELS="tgvn_full_gacs" GUIDE_ACCELS="4 8" SUPPORT_MASK=1 sbatch --array=0-1 --export=ALL \
#         -p radiology,a100_long --gres=gpu:a100:1 bigpurple/guided_recon_knee.sbatch
MODELS["tgvn_full_gacs"] = dict(MODELS["tgvn_full"], guide_acs=True)
# WALSH MAPS (2026-12-05 ablation). The online ESPIRiT maps (15 lines, kernel 4) are too smooth
# to follow the coil profile of small bright PDFS markers: the operator's map there is orthogonal
# to the marker's coil vector (0% captured, the offline target's maps 89%), the marker cannot sit
# at its own pixel and folds into the anatomy as a bright spot. Walsh (patch 5, stride 2, the box
# window -- the Hamming taper blurs exactly that profile change) reads the local coil covariance
# and follows it from the same 15 lines (.claude_bench/acs_sweep.py on bigpurple: 197 -> 53
# mismatched pixels over 195 val slices). Both the target's operator and the guide's own online
# maps use it; the target is still the offline SENSE image.
#     MODELS="guide_split_joint_sym_glogit_gacs_walsh" GUIDE_ACCELS=4 SUPPORT_MASK=1 \
#         sbatch --array=0 --export=ALL bigpurple/guided_recon_knee.sbatch
WALSH_SMAPS_KWS = dict(walsh_ks=5, walsh_stride=2, window="box")
MODELS["guide_split_joint_sym_glogit_gacs_walsh"] = dict(
    MODELS["guide_split_joint_sym_glogit_gacs"], online_smaps="walsh",
    online_smaps_kws=WALSH_SMAPS_KWS)
# THE TWO-STAGE CONTROL (2026-12-07): is reconstructing the guide JOINTLY worth more than
# reconstructing it first? Stage 1, lpdsnet_guide_gacs: the grid's LPDSNet trained on the guide
# alone (task joint_recon, guide_only) -- the joint runs' guide problem exactly: guide R_g with its
# 15-line ACS, its own online maps phase-aligned to the target's, the same g* and loss mask.
# Stage 2, guide_split_twostage_gacs: the guided GuideSplit the joint cells are built from
# (guide_split_ms32_dualcdl_gate1) with that LPDSNet, frozen, reconstructing its guide from the
# accelerated side k-space (GuideSplitNet guide_net: stage 1's net_bestval.ckpt at the same R_g).
# Launch stage 2 only after stage 1 has finished.
#     MODELS="lpdsnet_guide_gacs" GUIDE_ACCELS=4 SUPPORT_MASK=1 sbatch --array=0 ...
#     MODELS="guide_split_twostage_gacs" GUIDE_ACCELS=4 SUPPORT_MASK=1 sbatch --array=0 ...
# LPDSNet's speed settings (2026-12-07): the grid's lpdsnet cell never carried any, so it ran the
# Gauss complex conv on complex iterates. planar_state + the planar complex conv are LGGS's
# (LGGS_SPEED_TRAINING minus guided_compile, which only fuses the guided nets' glue): no parameter
# changes, the same map to fp roundoff (tests/test_planar_state.py, test_planar_conv.py).
LPDS_SPEED_TRAINING = dict(planar_state=True, complex_conv="planar")
MODELS["lpdsnet_guide_gacs"] = dict(MODELS["lpdsnet"], task="joint_recon", guided=True,
                                    guide_acs=True, training=dict(guide_only=True),
                                    speed=dict(training=LPDS_SPEED_TRAINING))
MODELS["guide_split_twostage_gacs"] = dict(MODELS["guide_split_ms32_dualcdl_gate1"],
                                           guide_acs=True, guide_net="lpdsnet_guide_gacs")
# LEARNED COIL MAPS (2026-12-07): guide_split_joint_sym_glogit_gacs with TGVN's sensitivity
# network inside (GuideSplitNet sens_net; models/learned_smaps.py): one NormUnet (TGVN's size,
# chans 8, pools 4) estimates the target's maps from its undersampled k-space and the guide's from
# the side k-space, trained end to end; complex, unit RSS, each phase-referenced to its own scan's
# low-resolution ACS image (Sljiva's phase_correct). The online ESPIRiT maps then only build the
# operator the net overrides. Against tgvn_c6_ownmaps_gacs: the same map estimator in both.
#     MODELS="guide_split_joint_sym_glogit_gacs_sme" GUIDE_ACCELS=4 SUPPORT_MASK=1 sbatch --array=0 ...
SME_KWS = dict(chans=TGVN_SIZE["sens_chans"], pools=TGVN_SIZE["sens_pools"], source="kspace",
               phase_ref="acs")
# gate_dK 5 (2026-12-07): the joint cells' every-layer gates cost a third of a step (A100, the
# g4 joint cell: 1.095 -> 0.742 s/step at gate_dK 5, .claude_bench/bench_gate.py) for no measured
# gain (g1: 25.762 at 5, 25.748 at 1), so this cell rebuilds them every 5 layers.
MODELS["guide_split_joint_sym_glogit_gacs_sme"] = dict(
    MODELS["guide_split_joint_sym_glogit_gacs"], model=dict(
        type="GuideSplit", params=dict(
            MODELS["guide_split_joint_sym_glogit_gacs"]["model"]["params"], sens_net=SME_KWS,
            gate_dK=5)))
# ... and its FAST CONTROL at a fully-sampled guide (2026-12-07): the g1 guided GuideSplit
# (guide_split_ms32_dualcdl, gate_dK 5 -- the best g1 run, gex1ig7x) with the same estimator. The
# net takes the side k-space and forms its guide image with the guide's learned maps, phase-
# referenced at the target's ACS width. Against tgvn_c6_ownmaps_R8_g1 (own maps) and tgvn_c6_R8_g1
# (given maps): does learning the maps close the same gap for GuideSplit?
#     MODELS="guide_split_ms32_dualcdl_sme" GUIDE_ACCELS=1 SUPPORT_MASK=1 sbatch --array=0 ...
MODELS["guide_split_ms32_dualcdl_sme"] = dict(MODELS["guide_split_ms32_dualcdl"], model=dict(
    type="GuideSplit", params=dict(MODELS["guide_split_ms32_dualcdl"]["model"]["params"],
                                   sens_net=SME_KWS)))
# L2 RESIDUALS (2026-12-08): guide_split_ms32_dualcdl with (mu/2) ||A x - K s||^2 in place of the
# two L1 residual terms (residual="l2": the duals a learned per-channel linear shrink, not a clip;
# mu_t0 0.1, mu_g0 1, affine in sigma as the clip's lam). The s-step then fuses the two contrasts'
# projected codes by a weighted average and LGGS's guided group threshold acts on that: MC-VarNet's
# squared coupling with the guided prior on the common latent only. _ms169: the latent at full code
# width (Ms = M = 169, K = I at init, the NCSR end) -- with L2 residuals nothing target-specific
# can escape through a sparse residual, so the 32-channel bottleneck forces a low-rank target; at
# 169 the guided threshold reaches all of the target's codes (it then contains LGGS's prior as a
# half-quadratic splitting). Base: gate_dK 5, the DualCDL prior settings.
#     MODELS="guide_split_ms32_dualcdl_l2 guide_split_ms169_dualcdl_l2" SUPPORT_MASK=1 \
#         sbatch --array=0-1 --export=ALL bigpurple/guided_recon_knee.sbatch
MODELS["guide_split_ms32_dualcdl_l2"] = dict(MODELS["guide_split_ms32_dualcdl"], model=dict(
    type="GuideSplit", params=dict(MODELS["guide_split_ms32_dualcdl"]["model"]["params"],
                                   residual="l2", mu_t0=0.1, mu_g0=1.0)))
MODELS["guide_split_ms169_dualcdl_l2"] = dict(MODELS["guide_split_ms32_dualcdl_l2"], model=dict(
    type="GuideSplit", params=dict(MODELS["guide_split_ms32_dualcdl_l2"]["model"]["params"],
                                   Ms=169)))
# THE FUSED PRIOR (2026-12-10, the user): guide_split_ms169_dualcdl_l2 plus LPDSNet's analysis
# sparsity on the target's own codes, lam_x ||A_t x||_1 through the same A_t as the coupling
# (code_l1; lam_x0 1e-3, LPDSNet's lam0) -- the codes sparse in their own right, pulled
# quadratically toward the common part K_t s, LGGS's guided group threshold on that common part:
# LPDSNet + MC-VarNet's coupling + LGGS. Ms 169 from here on (the l2 pair: Ms 169 +0.2 dB over 32
# at every checkpoint to 85k, 1.4x the step). _joint_..._l2x: the g4 joint cell
# (guide_split_joint_sym_glogit_gacs, ESPIRiT, its guide ACS) on the same prior, A_g g sparse
# too, gate_dK 5 (the joint cells' a third faster step; no loss measured at g1).
#     MODELS="guide_split_ms169_dualcdl_l2x" GUIDE_ACCELS=1 SUPPORT_MASK=1 sbatch --array=0 ...
#     MODELS="guide_split_joint_sym_glogit_gacs_l2x" GUIDE_ACCELS=4 SUPPORT_MASK=1 sbatch ...
FUSED_PRIOR = dict(Ms=169, residual="l2", mu_t0=0.1, mu_g0=1.0, code_l1=True, lam_x0=1e-3)
MODELS["guide_split_ms169_dualcdl_l2x"] = dict(MODELS["guide_split_ms169_dualcdl_l2"], model=dict(
    type="GuideSplit", params=dict(MODELS["guide_split_ms169_dualcdl_l2"]["model"]["params"],
                                   **FUSED_PRIOR)))
# THE L1-L1 PRIOR (2026-12-10): the fused prior with L1 couplings -- lam_x ||A_t x||_1 +
# lam_t ||A_t x - K_t s||_1 + lam_g ||A_g w - K_g s||_1 + R(s): compressed sensing with prior
# information's l1-l1 (Mota, Deligiannis & Rodrigues, IEEE TIT 2017), the prior K_t s learned. The
# l1 GuideSplit plus code_l1; the same cost as _l2x (a clip where it has a linear shrink).
L1L1_PRIOR = dict(FUSED_PRIOR, residual="l1")
MODELS["guide_split_ms169_dualcdl_l1x"] = dict(MODELS["guide_split_ms32_dualcdl"], model=dict(
    type="GuideSplit", params=dict(MODELS["guide_split_ms32_dualcdl"]["model"]["params"],
                                   **L1L1_PRIOR)))
# THE INCREMENTAL LADDER AT Ms 32, g1 (2026-12-10, the user: be scientific -- one change per step
# before committing to the fused prior). From the finished guide_split_ms32_dualcdl run (l1
# coupling, per-layer 1x1 maps and A_g, gated, gate_dK 5), each cell adds ONE change to the last:
#   _tied            LGGS's sharing: the four 1x1 latent maps (tie_K) and the guide dictionary A_g
#                    (tie_A_g; guided only -- w is fixed) shared by every layer. 2.85M -> ~1.1M
#   _tied_nogate     the 1x1 gate removed, K_c s = W_c s (the trained g1 gates came out ~flat)
#   _tied_nogate_l1x + LPDSNet's lam_x ||A_t x||_1 on the target's own codes (code_l1): l1-l1
#   _tied_nogate_l2x the l1x cell with squared couplings (residual "l2"): l1-l2
#     MODELS="guide_split_ms32_dualcdl_tied guide_split_ms32_dualcdl_tied_nogate #         guide_split_ms32_dualcdl_tied_nogate_l1x guide_split_ms32_dualcdl_tied_nogate_l2x" #         GUIDE_ACCELS=1 SUPPORT_MASK=1 sbatch --array=0-3 --export=ALL bigpurple/guided_recon_knee.sbatch
_LADDER = [("tied", dict(tie_K=True, tie_A_g=True)),
           ("nogate", dict(gate=False)),
           ("l1x", dict(code_l1=True, lam_x0=1e-3))]
_prev = "guide_split_ms32_dualcdl"
for _name, _kw in _LADDER:
    _cell = _prev + "_" + _name
    MODELS[_cell] = dict(MODELS[_prev], model=dict(
        type="GuideSplit", params=dict(MODELS[_prev]["model"]["params"], **_kw)))
    _prev = _cell
MODELS["guide_split_ms32_dualcdl_tied_nogate_l2x"] = dict(
    MODELS["guide_split_ms32_dualcdl_tied_nogate_l1x"], model=dict(
        type="GuideSplit", params=dict(
            MODELS["guide_split_ms32_dualcdl_tied_nogate_l1x"]["model"]["params"],
            residual="l2", mu_t0=0.1, mu_g0=1.0)))
# THE TIE x WIDTH x RESIDUAL GRID (2026-12-11, the user): after the ladder (code_l1 dropped: it
# cost ~0.2 dB with l1 couplings, nothing with l2), the two questions left -- does tying the 1x1
# latent maps and A_g across layers (LGGS's sharing, ~2.6x fewer parameters) cost accuracy, and
# does the latent width Ms help the l1 coupling the way it helps l2 (Ms 169 ahead of 32 at every
# checkpoint)? Every cell is the finished guide_split_ms32_dualcdl (gated, gate_dK 5, DualCDL
# prior) with only these changed:
#   width     Ms in 16 (= Mh, 2026-12-11), 32, 81 (9^2), 169 (= M, the full code: GGT reaches every code)
#   residual  "l1" (soft-threshold coupling) or "l2" (QuadraticDual, mu_t0 0.1, mu_g0 1)
#   tie       untied, or "_tied": tie_K + tie_A_g, or "_adj": K untied, its adjoint tied,
#             K^H = W^H exactly (tie_adjoint; 2026-12-11, the user: K is only a matrix multiply,
#             so a learned second map for its adjoint has no place in the unrolling -- halves the
#             per-layer latent maps, the threshold's W's stay LGGS's shared ones), or "_tieAg" /
#             "_adj_tieAg": tie_A_g ALONE, K per layer (2026-12-12, the user). Replacing one weight
#             family of the trained Ms 32 net by a single map for all 30 layers cost 0.5 dB for A_g
#             and 4-6 dB for K, A_t or B_t: is A_g the part that is free to share?
# Names: guide_split_ms{Ms}_dualcdl[_l2][_tied|_adj|_tieAg|_adj_tieAg]. The gate stays on throughout (one change from the
# finished runs); the Ms 32 pair _tied / _tied_nogate measures the gate on its own.
#     MODELS="<missing cells>" GUIDE_ACCELS=1 SUPPORT_MASK=1 sbatch --array=0-(n-1) ...
GRID_MS = (16, 32, 81, 169)
GRID_RESIDUALS = ("l1", "l2")
GRID_TIE = {None: {}, "tied": dict(tie_K=True, tie_A_g=True), "adj": dict(tie_adjoint=True),
            "tieAg": dict(tie_A_g=True), "adj_tieAg": dict(tie_adjoint=True, tie_A_g=True)}


def grid_cell(ms, residual, tie):
    return (f"guide_split_ms{ms}_dualcdl" + ("_l2" if residual == "l2" else "")
            + (f"_{tie}" if tie else ""))


for _ms in GRID_MS:
    for _res in GRID_RESIDUALS:
        for _tie, _tie_kw in GRID_TIE.items():
            _cell = grid_cell(_ms, _res, _tie)
            _kw = dict(Ms=_ms)
            if _res == "l2":
                _kw.update(residual="l2", mu_t0=0.1, mu_g0=1.0)
            _kw.update(_tie_kw)
            _spec = dict(MODELS["guide_split_ms32_dualcdl"], model=dict(
                type="GuideSplit", params=dict(
                    MODELS["guide_split_ms32_dualcdl"]["model"]["params"], **_kw)))
            if _cell in MODELS:
                # the cells that already ran under these names must be the same nets
                assert MODELS[_cell]["model"] == _spec["model"], _cell
            if _tie in ("tieAg", "adj_tieAg"):
                # the online maps their twins (and TGVN full) trained on, 0.05, not today's
                # ONLINE_ESPIRIT_ROWSPACE: the shared A_g is the only change
                _spec["online_smaps_kws"] = dict(_spec.get("online_smaps_kws") or {},
                                                 thresh_rowspace=0.05)
            MODELS[_cell] = _spec
# SMALL CODE, WIDE LATENT (2026-12-12, the user): the opposite of the width grid -- Ms held at 169,
# the code M shrunk to 81 or 32. M sets the size of everything but the latent's own prior (the three
# dictionaries ~ M P^2, K ~ M Ms), so 4.9M parameters fall to 2.4M and 0.96M while the guided group
# threshold keeps its 169 channels. K's adjoint tied; the M = 169 end is guide_split_ms169_dualcdl_adj,
# whose online maps (thresh_rowspace 0.05) these keep. Names: guide_split_m{M}_ms169_dualcdl_adj.
for _m in (32, 81):
    MODELS[f"guide_split_m{_m}_ms169_dualcdl_adj"] = dict(
        MODELS["guide_split_ms169_dualcdl_adj"],
        model=dict(type="GuideSplit", params=dict(
            MODELS["guide_split_ms169_dualcdl_adj"]["model"]["params"], M=_m)),
        online_smaps_kws=dict(thresh_rowspace=0.05))
MODELS["guide_split_joint_sym_glogit_gacs_l2x"] = dict(
    MODELS["guide_split_joint_sym_glogit_gacs"], model=dict(
        type="GuideSplit", params=dict(
            MODELS["guide_split_joint_sym_glogit_gacs"]["model"]["params"], gate_dK=5,
            **FUSED_PRIOR)))
for _kind in ("conv3", "conv3x2", "unet"):
    MODELS[f"lggs_gkey_{_kind}"] = dict(
        MODELS["lggs_guide_w_qkrandn"], model=dict(MODELS["lggs_guide_w_qkrandn"]["model"],
                                                   params=dict(MODELS["lggs_guide_w_qkrandn"]
                                                               ["model"]["params"],
                                                               guide_key=_kind)))
# THE GUIDE KEY MAPS ON THE DUALCDL DEFAULTS (2026-12-04; replacing the lggs_gkey_* runs, which
# were on the original LGGS): lggs_dualcdl plus the guide's own W's (separate_guide_w, which the
# key maps need) and guide_key. Under complex_proj every key-net conv is complex-linear; at Mh 16 the
# 3x3 is ~49k, the 3x3 x2 ~58k, and the UNet at width 16 (complex) ~0.2M.
#     MODELS="lggs_dualcdl_gkey_conv3 lggs_dualcdl_gkey_conv3x2 lggs_dualcdl_gkey_unet" SUPPORT_MASK=1 \
#         sbatch --array=0-2 --export=ALL bigpurple/guided_recon_knee.sbatch
for _kind in ("conv3", "conv3x2", "unet"):
    MODELS[f"lggs_dualcdl_gkey_{_kind}"] = dict(
        MODELS["lggs_dualcdl"], model=dict(MODELS["lggs_dualcdl"]["model"], params=dict(
            MODELS["lggs_dualcdl"]["model"]["params"], separate_guide_w=True, guide_key=_kind,
            **({"guide_key_width": 16} if _kind == "unet" else {}))))
for _base in ("lpdsnet", "tgvn_c6", "lggs_guide_w"):
    MODELS[f"{_base}_ssdu"] = dict(
        MODELS[_base], training=dict(MODELS[_base].get("training") or {}, **SSDU_TRAINING))
MODELS["tgvn_c6_ssdu"]["model"] = dict(
    MODELS["tgvn_c6"]["model"], params=dict(MODELS["tgvn_c6"]["model"]["params"],
                                            output="complex"))

# Bridge starting points for i2sb-TGVN (sb/i2sb_recon.py::bridge_start), at every sweep depth so
# the launcher can pick the settled one: sbtgvn_c<N>_<start>.
BRIDGE_STARTS = ("guide", "adjoint", "acs")
for _n in TGVN_CASCADE_SWEEP:
    for _src in BRIDGE_STARTS:
        MODELS[f"sbtgvn_c{_n}_{_src}"] = dict(
            task="i2sb_recon", guided=True, grid_base="varnet", pad_multiple=1, x1_source=_src,
            model=dict(type="BridgeTGVN", params=dict(guided=True, cond_sigma=True,
                                                      **dict(TGVN_SIZE, num_cascades=_n),
                                                      **SCHEDULE)))
# ... and LGGS as the bridge regressor (models/guided_lpds.py::BridgeLGGS): the knee LGGS cell's
# architecture and speed settings, started at the bridge state: sblggs_<start>.
for _src in BRIDGE_STARTS:
    MODELS[f"sblggs_{_src}"] = dict(
        task="i2sb_recon", guided=True, grid_base="mggrouplpds", pad_multiple=2, x1_source=_src,
        model=dict(type="BridgeLGGS", params=dict(LGGS_PARAMS, **SCHEDULE)),
        speed=dict(params=LGGS_SPEED_PARAMS, training=LGGS_SPEED_TRAINING))

# ... and the PLAIN UNet bridge baselines (models/sb_recon_unet.py::SBReconUnet), the I2SB-Recon
# setup of arXiv 2411.14269: an ADM UNet that never sees (y, E) -- the measurement enters only
# through x1 = E^H y and the sampler's CG step. The knee i2sb UNet's size (config/knee/i2sb/
# unet_R8.json). "sbunet" is unguided; "sbunet_guided" also takes the guide (PD) image as two
# extra input channels and nothing else. Both start at the zero-filled image, so they share the
# "adjoint" bridge calibration with sbtgvn_c*_adjoint.
SBUNET_PARAMS = dict(cond_x1=True, model_channels=64, num_res_blocks=2, channel_mult=[1, 2, 3, 4],
                     attention_resolutions=[40], image_size=320, num_heads=4,
                     num_head_channels=32, dropout=0.0, use_scale_shift_norm=True,
                     resblock_updown=False, conv_resample=True, t0=1e-4, T=1.0)
for _name, _guided in (("sbunet", False), ("sbunet_guided", True)):
    MODELS[_name] = dict(
        task="i2sb_recon", guided=_guided, grid_base="varnet", pad_multiple=1,
        x1_source="adjoint",
        model=dict(type="SBReconUnet", params=dict(SBUNET_PARAMS, guided=_guided, **SCHEDULE)))

# "sbunet_inv": I2SB-INVERSION (Wang et al., arXiv 2411.14269) as its code runs it
# (github.com/zhyjSIAT/I2SB-Inversion, i2sb-inversion/: train.py, i2sb/runner.py, i2sb/network.py,
# i2sb/ckpt_util.py::config_cartesian, sample.py). What is THEIRS:
#   start      x1 = the guide (PD) image, fully sampled, coil-combined with its OWN maps (online
#              ESPIRiT on its own centre; theirs: T1 with T1's maps)        i2sb.guide_maps "own"
#   net        ADM, 256 channels, 2 res blocks, mult (1,1,2,2,4,4), attention at downsampling
#              8/16/32 (their "32,16,8" at 256 px -> 40/20/10 px at our 320), 64-ch heads,
#              resblock_updown, scale-shift norm, no dropout, RANDOM init (their pretrained-ADM
#              load is commented out in network.py), 2 channels in/out: ONLY x_t and the step
#              (--cond-x1 off), no guide channels; it predicts eps, x0 = x_t - std_fwd * eps
#   sampling   80 NFE, stochastic posterior (eta 1), CG (7 iters, lam 7e-5) on EVERY x0
#              prediction, no final hard DC, no support mask; then the INVERSION -- a
#              deterministic walk back up the bridge from that recon (their code's update and
#              sign; sb/i2sb_recon.py::bridge_inversion) -- and a second 80-NFE CG pass from it
#              (i2sb_inversion_sample; scripts/eval_i2sb_recon_dc.py --inversion --nfe 80).
# What is OURS, unified across the i2sb baselines (the user's call, 2026-11-11): the bridge
# (Brownian, tau; theirs the I2SB beta schedule), the data protocol (per-volume p95 normalization
# -- theirs divides each slice by its max --, PDFS target under the operator's maps, measured
# k-space + AWGN, online maps for E), the 320 px grid, and the WHOLE TRAINING PROTOCOL: the grid's
# optimizer, LR, cosine schedule, clipping, batch, step budget and validation (20 NFE, every val
# slice, first pass only) -- not their AdamW 1e-5 / StepLR(1000, 0.99) / EMA 0.99 / no clipping /
# batch 16 -- and the shared OBJECTIVE, complex-MSE on x0_hat, not their eps-matching MSE (set
# training.loss_target "eps" for theirs). The net still outputs eps, x0_hat = x_t - std_fwd * eps.
I2SBINV_UNET = dict(cond_x1=False, guided=False, predict="eps", model_channels=256,
                    num_res_blocks=2, channel_mult=[1, 1, 2, 2, 4, 4],
                    attention_resolutions=[40, 20, 10], image_size=320, num_heads=4,
                    num_head_channels=64, dropout=0.0, use_scale_shift_norm=True,
                    resblock_updown=True, conv_resample=True, t0=1e-4, T=1.0)
MODELS["sbunet_inv"] = dict(
    task="i2sb_recon", guided=True, grid_base="varnet", pad_multiple=1, x1_source="guide",
    model=dict(type="SBReconUnet", params=dict(I2SBINV_UNET, **SCHEDULE)),
    i2sb=dict(guide_maps="own", support_thresh=None, support_state=False))
# "sbunet_inv_crop": the same net, trained CROPPED TO BATCH (training/i2sb_recon.py "CROP TO
# BATCH"): each slice's image-domain pair centre-cropped to 320 x 320 (the readout oversampling
# dropped) and SBINV_CROP_BATCH slices stacked per step, instead of one full 640 x 368 slice.
# Its own cell name, so it never resumes the uncropped run's directory. SUPERSEDED by
# sbunet_inv_stable below: this one keeps the recipe that collapsed (Adam 5e-4, no warmup).
SBINV_CROP_BATCH = 4
MODELS["sbunet_inv_crop"] = dict(
    MODELS["sbunet_inv"], training=dict(crop=[320, 320], crop_batch=SBINV_CROP_BATCH))

# RETRAINING THE I2SB BASELINE after the sbunet_inv collapse (2026-11-20): its activations grew to
# ~1e17 through the residual stream, the final GroupNorm overflowed, and from ~5k steps on every
# tensor but the output head got EXACTLY zero gradient -- a silent failure, the loss stayed finite.
# These cells take the recipe of the BraTS bridge regressors that did train, unchanged otherwise
# (the guide as the bridge start, on its own maps). Launch: bigpurple/i2sb_retrain_knee.sbatch.
#   sbunet_small     a SMALL I2SB UNet, the BraTS one's size (config/BraTS/i2sb_unet_t1.json: 64
#                    channels, mult 1-2-3-4, 2 res blocks, attention at downsample 4 and 8, x0
#                    head), ~23M parameters; it sees x_t only, as I2SB-Inversion's net does
#   sbunet_small_x1  the same UNet that ALSO sees the guide x1 at every step (cond_x1: x1's two
#                    planar channels concatenated to x_t's)
#   sbcdl            SBCDLNet (models/sb_recon_cdl.py) at the BraTS SBCDL's size (K 30, M 169, P 7,
#                    s 2), complex filters on [x_t, x1]
# All: Adam 1e-4, clip 1.0, linear warmup over RETRAIN_WARMUP steps then cosine (scheduler
# "WarmupCosine"), cropped to batch (320 x 320 x RETRAIN_CROP_BATCH), train/grad_norm +
# train/zero_grad_frac logged and dead_grad_alarm stopping the run if the net is cut off again, and
# validation at a seeded RANDOM step per slice (val_step None) instead of t = 1 only -- which
# picked sbunet_inv's first check.
# PHASE-CORRECTED, OFFLINE PAIRS (2026-11-20; training/i2sb_recon.py "OFFLINE PAIRS"): training
# pairs come from the offline PDFS maps applied to BOTH scans (the user found PD and PDFS maps
# practically identical), each rotated by the phase of its own centre-block image -- no online
# ESPIRiT per step, so training runs at network speed. To keep one phase convention end to end,
# the operator's online maps are phase-corrected too (phase_correct) and the guide is combined under
# them at validation (guide_maps "operator", the same maps for both scans, as in training).
RETRAIN_WARMUP, RETRAIN_CROP_BATCH = 5000, 4
RETRAIN_TRAINING = dict(crop=[320, 320], crop_batch=RETRAIN_CROP_BATCH, clip_grad=1.0,
                        dead_grad_alarm=0.5)
RETRAIN_OPTIM = dict(type="Adam", params=dict(lr=1e-4))
RETRAIN_SCHED = dict(type="WarmupCosine",
                     params=dict(warmup_steps=RETRAIN_WARMUP, T_max=300000, eta_min=1e-6))
RETRAIN_I2SB = dict(guide_maps="operator", train_pairs="offline", support_thresh=None,
                    support_state=False, val_step=None)
RETRAIN_SMAPS_KWS = dict(phase_correct=True)
SBUNET_SMALL = dict(cond_x1=False, guided=False, predict="x0", model_channels=64,
                    num_res_blocks=2, channel_mult=[1, 2, 3, 4], attention_resolutions=[80, 40],
                    image_size=320, num_heads=4, num_head_channels=32, dropout=0.0,
                    use_scale_shift_norm=True, resblock_updown=False, conv_resample=True,
                    t0=1e-4, T=1.0)
SBCDL_PARAMS = dict(K=30, M=169, P=7, s=2, t0=0.0, deg_eta=2, deg_tau=2, init=True)
_RETRAIN = dict(task="i2sb_recon", guided=True, grid_base="varnet", pad_multiple=1,
                x1_source="guide", i2sb=RETRAIN_I2SB, online_smaps_kws=RETRAIN_SMAPS_KWS,
                training=RETRAIN_TRAINING, optimizer=RETRAIN_OPTIM, scheduler=RETRAIN_SCHED)
for _name, _cx1 in (("sbunet_small", False), ("sbunet_small_x1", True)):
    MODELS[_name] = dict(_RETRAIN, model=dict(
        type="SBReconUnet", params=dict(SBUNET_SMALL, cond_x1=_cx1, **SCHEDULE)))
MODELS["sbcdl"] = dict(_RETRAIN, model=dict(type="SBReconCDL",
                                            params=dict(SBCDL_PARAMS, **SCHEDULE)))
# THE sbunet_small_x1 FAMILY (2026-11-25): the small UNet that also sees x1 (cond_x1), on the
# retraining recipe, from either start, with or without TRAINING-TIME DATA CONSISTENCY
# (training/i2sb_recon.py: the loss scores x0 after the sampler's CG step, implicit backprop):
#   sbunet_small_x1          guide (PD) -> target bridge                       (defined above)
#   sbunet_small_x1_zf       zero-filled E^H y -> target bridge (no PD anywhere: x1 is the
#                            measurement; offline pairs build y and E under the offline maps)
#   sbunet_small_x1_cg       guide -> target, trained through the CG step
#   sbunet_small_x1_zf_cg    zero-filled -> target, trained through the CG step
# The _cg cells use the sampler's CG (I2SB_DC: 7 iterations, lam 2) in training, at single-pass
# validation and in the full sampler alike. Run them with the support mask (SUPPORT_MASK=1: loss
# and metrics on the anatomy, and the sampler's hard support on every x0 prediction).
TRAIN_DC = dict(train_dc_iters=I2SB_DC["dc_iters"], train_dc_lam=I2SB_DC["dc_lam"], **I2SB_DC)
MODELS["sbunet_small_x1_zf"] = dict(MODELS["sbunet_small_x1"], x1_source="adjoint")
MODELS["sbunet_small_x1_cg"] = dict(MODELS["sbunet_small_x1"],
                                    i2sb=dict(MODELS["sbunet_small_x1"]["i2sb"], **TRAIN_DC))
MODELS["sbunet_small_x1_zf_cg"] = dict(MODELS["sbunet_small_x1_zf"],
                                       i2sb=dict(MODELS["sbunet_small_x1_zf"]["i2sb"], **TRAIN_DC))
# LOWER CG WEIGHT (2026-11-30): the lam sweep on the CG-trained pair favours lam 0.1 - 0.5 at
# inference. A net trained on the CG OUTPUT sees what the CG leaves (the aliasing a light prior
# lets through) and learns to undo it, so it needs no heavy pull towards its own guess. These train
# AND sample at the lower lam (train_dc_lam = dc_lam); everything else is the _cg cell's.
for _base in ("sbunet_small_x1_cg", "sbunet_small_x1_zf_cg"):
    for _lam in (0.1, 0.5):
        MODELS[f"{_base}_lam{_lam:g}"] = dict(
            MODELS[_base], i2sb=dict(MODELS[_base]["i2sb"], train_dc_lam=_lam, dc_lam=_lam))
# HYBRID-START BRIDGES (2026-11-30): x1 = the k-space hybrid, the measured PDFS lines kept and the
# guide's everywhere else, x1 = S^H F^-1 (y + (1 - M) F S x_g) = E^H y + (I - E^H E) x_g
# (sb/i2sb_recon.py::guide_hybrid; scripts/hybrid_start_preview.py shows it). Already consistent
# with y on the measured lines, alias-free, the guide supplying the null space: a SHORTER bridge
# than guide -> target (only the unmeasured contrast is left to fix), so it may want a smaller tau
# than the guide start's (--tau / the launcher's TAU). The sbunet_small_x1 recipe otherwise (offline
# pairs: the guide image phase-corrected by its own centre block, as the guide start's):
#   sbunet_small_x1_hyb              x1_source "hybrid_phase": the guide rotated into the
#                                    target's low-res phase, one LS scale (from the ACS block)
#   sbunet_small_x1_hyb_ratio        "hybrid_ratio": the guide times the low-res complex ratio
#                                    target / guide (its low-frequency contrast made the target's)
#   sbunet_small_x1_hyb_cg_lam0.5    hyb, trained and sampled through the CG step at lam 0.5
# ("hybrid", the raw splice, is available as an x1_source too.)
MODELS["sbunet_small_x1_hyb"] = dict(MODELS["sbunet_small_x1"], x1_source="hybrid_phase")
MODELS["sbunet_small_x1_hyb_ratio"] = dict(MODELS["sbunet_small_x1"], x1_source="hybrid_ratio")
MODELS["sbunet_small_x1_hyb_cg_lam0.5"] = dict(
    MODELS["sbunet_small_x1_hyb"],
    i2sb=dict(MODELS["sbunet_small_x1_hyb"]["i2sb"], **dict(TRAIN_DC, train_dc_lam=0.5,
                                                            dc_lam=0.5)))
# I2SB-TGVN ON THE SAME RECIPE (2026-11-25): BridgeTGVN (models/tgvn/adapter.py; 6 cascades, the
# tgvn_c6 size) as the whole regressor -- its cascades start at x_t and carry TGVN's own data
# consistency on y and trust guidance on the PD side scan, so the expectation E[x0 | x_t, y, guide]
# is ONE network and the sampler needs NO CG step (dc_iters 0). x1 needs no extra channel: the
# guide start's x1 is the guide (TGVN's trust term reads it), the zero-filled start's is E^H y (its
# data consistency reads y). The sbunet_small_x1 recipe otherwise -- Adam 1e-4 + warmup/cosine,
# clip 1, the collapse alarm, random-step validation, support masking via SUPPORT_MASK=1 -- with two
# differences: no crop (TGVN reads (y, E) on each slice's full grid: one uncropped slice per step),
# and MEASURED training pairs (2026-11-30), not offline ones: every step measures as validation and
# sampling do -- online ESPIRiT from the mask's ACS (thresh_eig 0: unit-norm maps everywhere, so
# TGVN's trust projector is never singular), phase-corrected, x0 combined under those maps. ESPIRiT
# costs ~27 ms per slice, small next to a 6-cascade TGVN step, and train / validation / test then
# share one operator.
for _src, _tag in (("guide", "guide"), ("adjoint", "zf")):
    MODELS[f"sbtgvn_c6_rt_{_tag}"] = dict(
        _RETRAIN, x1_source=_src,
        model=dict(type="BridgeTGVN", params=dict(guided=True, cond_sigma=True,
                                                  **dict(TGVN_SIZE, num_cascades=6), **SCHEDULE)),
        i2sb=dict(RETRAIN_I2SB, dc_iters=0, train_pairs="measured"),
        training=dict(RETRAIN_TRAINING, crop=None, crop_batch=1))
# "sbunet_inv_stable": the BASELINE again -- I2SB-Inversion's 553M ADM, eps head, x_t only,
# exactly sbunet_inv's network -- trained so that it cannot repeat the collapse. What blew up was
# the activations (time embedding -> FiLM -> residual stream, ~10x per level), and under Adam the
# per-parameter step is ~lr whatever the gradient or the clip, so the LEARNING RATE is the lever:
#   lr       1e-5, I2SB-Inversion's own (train.py: their AdamW at l2_norm 0, i.e. Adam), not the
#            grid's 5e-4; RETRAIN_WARMUP-step linear warmup, then cosine to 1e-7
#   EMA      0.99, theirs; validation and net_bestval.ckpt use the average
#   crop     320 x 320, SBINV_STABLE_BATCH slices per step: 2 x 320^2 is fewer pixels than the one
#            640 x 368 slice the original run fit in memory
#   + the shared retraining settings: clip 1.0, the collapse alarm, random-step validation, and
#     the phase-corrected offline pairs (so its guide is on the operator's maps, not its own)
SBINV_STABLE_BATCH = 2
MODELS["sbunet_inv_stable"] = dict(
    MODELS["sbunet_inv"], i2sb=dict(MODELS["sbunet_inv"]["i2sb"], **RETRAIN_I2SB),
    online_smaps_kws=RETRAIN_SMAPS_KWS,
    training=dict(RETRAIN_TRAINING, crop_batch=SBINV_STABLE_BATCH, ema_decay=0.99),
    optimizer=dict(type="Adam", params=dict(lr=1e-5)),
    scheduler=dict(type="WarmupCosine",
                   params=dict(warmup_steps=RETRAIN_WARMUP, T_max=300000, eta_min=1e-7)))
# "sbunet_inv_x1" (2026-11-24): sbunet_inv_stable's full-size 553M ADM and its whole stable recipe
# (lr 1e-5, warmup + cosine, EMA 0.99, 2 crops per step, clip, collapse alarm, offline pairs),
# with ONE change: cond_x1, so the regressor also sees x1 -- here the fully-sampled guide (PD)
# image, the bridge's start -- as two extra planar input channels at every step, as
# sbunet_small_x1 does over sbunet_small. The small pair showed the guide channel helps a lot
# (paired data: structure transfers between contrasts); this is the same comparison at full scale.
MODELS["sbunet_inv_x1"] = dict(
    MODELS["sbunet_inv_stable"],
    model=dict(MODELS["sbunet_inv_stable"]["model"],
               params=dict(MODELS["sbunet_inv_stable"]["model"]["params"], cond_x1=True)))

# GUIDE CONTRAST TRANSFER (models/contrast_transfer.py; task "contrast_transfer",
# training/contrast_transfer.py): tiny nets mapping the PD guide -- as a guided net receives it,
# coil-combined under the operator's maps -- onto the PDFS target, pretrained on their own and
# then FROZEN inside LGGS (the lggs_<ct> cells below), which then pools by similarity in a
# PDFS-like guide. Torch: torch/contrast_transfer_knee.sbatch. Run dirs:
# trained_nets/guided_recon/knee/<RUN_TAG>/ct_<...>_R8_g1; LGGS loads its net_bestval.ckpt.
TRANSFER_NETS = {
    "ct_pixel":       dict(arch="pixel", mode="mag", width=32, depth=3),        # 1.2k params
    "ct_patch3":      dict(arch="patch", mode="mag", width=32, depth=3, kernel=3),  # 1.4k
    "ct_patch7":      dict(arch="patch", mode="mag", width=32, depth=3, kernel=7),  # 2.7k
    "ct_unet8":       dict(arch="unet", mode="mag", width=8, levels=2),         # 6.5k
    "ct_unet16":      dict(arch="unet", mode="mag", width=16, levels=2),        # 26k
    "ct_unet16_cplx": dict(arch="unet", mode="complex", width=16, levels=2),    # 26k
}
TRANSFER_DEFAULT = tuple(TRANSFER_NETS)
# short and cheap: the nets are tiny, the cost is the measurement (online ESPIRiT per slice).
# The loader serves one slice (volumes differ in size); batch_size slices per step are
# centre-cropped to `crop` and stacked (training/contrast_transfer.py).
TRANSFER_TRAINING = dict(num_epochs=200, steps_per_epoch=100, val_every_epochs=10,
                         val_slices=200, loss_type="l1", loss_on="mag", clip_grad=None,
                         batch_size=4, crop=[320, 320])
TRANSFER_OPTIM = dict(type="Adam", params=dict(lr=1e-3))
TRANSFER_SCHED = dict(type="CosineAnnealingLR", params=dict(T_max=200 * 100, eta_min=1e-5))
for _name, _p in TRANSFER_NETS.items():
    MODELS[_name] = dict(
        task="contrast_transfer", guided=True, grid_base="varnet", pad_multiple=1,
        model=dict(type="ContrastTransfer", params=dict(_p)),
        training=dict(TRANSFER_TRAINING,
                      **({"loss_on": "complex"} if _p["mode"] == "complex" else {})),
        optimizer=TRANSFER_OPTIM, scheduler=TRANSFER_SCHED)
    # ... and LGGS with that transfer frozen in front of its guide: lggs_<ct name>, the knee LGGS
    # cell otherwise unchanged (needs the transfer's pretraining to have finished)
    MODELS[f"lggs_{_name}"] = dict(
        task="recon", guided=True, grid_base="mggrouplpds", pad_multiple=2,
        model=dict(type="LGGS", params=LGGS_PARAMS),
        speed=dict(params=LGGS_SPEED_PARAMS, training=LGGS_SPEED_TRAINING),
        transfer=_name)

# Per-start bridge temperature. The gap x0 - x1 differs completely between starts (aliasing for
# "adjoint", blur for "acs", CONTRAST for "guide"), so each gets its own calibration, written by
# `scripts/calibrate_recon_bridge.py <config> --json BRIDGE_TAU_DIR/<start>_R<R>.json` (the bridge
# launcher does it on first use). tau = TAU_MARGIN x the intensity-relative gap rule: the margin is
# the user's 2026-11-05 call on the zero-filled start (0.03 against a relative gap rule of 0.0212,
# "a slightly wider ladder is the safer side"), kept for every start. Without a file a start falls
# back to TAU / TAU_REF above (the zero-filled calibration).
BRIDGE_TAU_DIR = "config/knee/guided/bridge_tau"
TAU_MARGIN = 0.03 / 0.0212          # on the intensity-relative gap rule (tau_scale "x1_rms")
TAU_MARGIN_ABS = 0.03 / 0.0234      # on the absolute gap rule (tau_scale "none")
# The calibration files are keyed by NORMALIZATION, the RUN_TAG and the noise preset too: a gap
# measured under one intensity convention, sampling protocol (s4: adjust_accel off) or noise level
# is not the gap under another.


def bridge_tau(start, r, root=REPO, normalization=None):
    """(tau, tau_ref, calibrated) for bridge start `start` at main R `r`. tau_ref is None for an
    absolute tau (tau_scale "none"). No file -> the zero-filled fallback TAU / TAU_REF."""
    norm = normalization or NORMALIZATION
    absolute = norm != "fixed"
    p = os.path.join(root, BRIDGE_TAU_DIR, f"{start}_R{r}_{norm}_{RUN_TAG}{_noise_suffix()}.json")
    if not os.path.exists(p):
        return TAU, (None if absolute else TAU_REF), False
    with open(p) as f:
        cal = json.load(f)
    if absolute:
        return float(f"{TAU_MARGIN_ABS * cal['tau_abs']:.4g}"), None, True
    return (float(f"{TAU_MARGIN * cal['tau_rel']:.4g}"), float(f"{cal['tau_ref']:.4g}"), True)

# PSNR / SSIM with a FIXED peak of 1 (the user's call, 2026-11-24): the per-volume normalization
# (VOLUME_STAT -> volume_target 1) is meant to bring magnitudes to roughly [0, 1], so 1 is the
# range, and a per-slice peak |gt| ("gt_max", used before) would let a single bright spot -- common
# in MR -- move a slice's score. The same convention as scripts/dump_eval.py.
METRIC_RANGE = 1.0


def grid_cells(r, tags):
    """{grid model tag: config} for the mg grid's knee cells used as templates, at R."""
    tags = sorted(set(tags) | {"lpdsnet"})
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([sys.executable, os.path.join(REPO, "scripts", "make_mg_recon_configs.py"),
                        "--out", d, "--anatomy", ANATOMY, "--accels", str(r), "--only", *tags],
                       check=True, cwd=REPO, stdout=subprocess.DEVNULL)
        out = {}
        for t in tags:
            with open(os.path.join(d, ANATOMY, "mg", f"{t}_R{r}.json")) as f:
                out[t] = json.load(f)
        return out


# DataLoader workers per run (2026-12-07; was 8). The paired loader needs ~1 item per step and 4
# workers deliver ~5x that; at 8 (x 4 torch threads each) they starve the training process on its
# 16 CPUs -- the online ESPIRiT's host-side work slowed 45%, an LPDSNet guide step 0.234 -> 0.289 s
# on one A100 (.claude_bench/bench_lpds.py; batches never waited at 2, 4 or 8). Speed only.
LOADER_WORKERS = 4


def _data(split, base_split, pad_multiple):
    keep = ("batch_size", "start_slice", "end_slice", "organ_mask_source")
    return {"name": "fastmri_paired",
            "split_csv": f"{SPLITS}/{split}.csv",
            "kspace_roots": list(KSPACE_ROOTS),
            **{k: base_split[k] for k in keep if k in base_split},
            **({"scale_fac": PDFS_SCALE_FAC, "side_scale_fac": PD_SCALE_FAC}
               if NORMALIZATION == "fixed" else
               {"volume_scales": VOLUME_SCALES, "volume_stat": VOLUME_STAT,
                "side_volume_stat": SIDE_VOLUME_STAT, "volume_target": 1.0}),
            "target": TARGET,
            "smap_root": PDFS_MAPS,
            "pad_multiple": pad_multiple,
            "num_workers": LOADER_WORKERS}


# ONE tau for every bridge cell (--tau; the launchers' TAU), e.g. to compare starting points at
# the SAME bridge temperature rather than each at its own calibrated one. Replaces the per-start
# calibration, and tags the cell names (and so the run dirs) with "_tau<value>" so these runs never
# share a directory with calibrated ones. None = per-start calibration (BRIDGE_TAU_DIR).
TAU_OVERRIDE = None


def bridge_tau_path(r, model):
    """Where a bridge cell's start-point calibration lives, else None (also under --tau)."""
    spec = MODELS[model]
    if spec["task"] != "i2sb_recon" or TAU_OVERRIDE is not None:
        return None
    return (f"{BRIDGE_TAU_DIR}/{spec.get('x1_source', X1_SOURCE)}_R{r}_{NORMALIZATION}_{RUN_TAG}"
            f"{_noise_suffix()}.json")


def cell_name(r, model, g):
    name = f"{model}_R{r}" + (f"_g{g}" if MODELS[model]["guided"] else "")
    if TAU_OVERRIDE is not None and MODELS[model]["task"] == "i2sb_recon":
        name += f"_tau{TAU_OVERRIDE:g}"
    return name


def make_config(r, model, g, grid):
    spec = MODELS[model]
    base = grid[spec["grid_base"]]
    model_block = spec["model"] if spec["model"] is not None else base["model"]
    pad = (spec["pad_multiple"] if spec["pad_multiple"] is not None
           else base["data"]["train"]["pad_multiple"])
    training = {k: v for k, v in base["training"].items() if k != "log_levels"}
    training["metric_range"] = METRIC_RANGE
    if NOISE_PRESETS[NOISE] is not None:
        training.update(NOISE_PRESETS[NOISE], noise_dist="uniform")
    training["val_noise_std"] = VAL_NOISE_STD
    if SUPPORT_MASK:
        training["use_organ_mask"] = True
    if TRAIN_RECIPE == "sljiva":
        training["clip_grad"] = SLJIVA_RECIPE["clip_grad"]
    speed = spec.get("speed") or {}
    training.update(speed.get("training", {}))
    training.update(spec.get("training") or {})
    mri = dict(grid["lpdsnet"]["mri"], guide_R=int(g), guide_acs_lines=0,
               guide_mask_dist="uniform")
    if spec.get("online_smaps"):
        # a cell's own online-map method ("walsh": the *_walsh cells), the grid's options dropped
        mri["online_smaps"] = spec["online_smaps"]
        mri["online_smaps_kws"] = {}
    if mri.get("online_smaps") == "espirit":
        # the fast online ESPIRiT (ESPIRIT_SPEED) under any of the grid's or the cell's options
        mri["online_smaps_kws"] = dict(ESPIRIT_SPEED, thresh_rowspace=ONLINE_ESPIRIT_ROWSPACE,
                                       **(mri.get("online_smaps_kws") or {}))
    if spec.get("online_smaps_kws"):
        # a cell's own online-map options on top of the grid's (e.g. phase_correct)
        mri["online_smaps_kws"] = dict(mri.get("online_smaps_kws") or {},
                                       **spec["online_smaps_kws"])
    if spec.get("guide_acs") and int(g) > 1:
        # the guide's own ACS block; a joint recon calibrates the guide's maps on it
        mri["guide_acs_lines"] = GUIDE_ACS_LINES
        if spec["task"] == "joint_recon":
            mri["guide_smaps"] = "online"
    if int(g) > 1 and spec["task"] in ("recon", "joint_recon"):
        # COMPLEMENTARY validation sampling (2026-11-17): the target keeps lines at offset 0, the
        # accelerated guide samples midway between its own spacing, so the two scans' lines
        # interleave instead of coinciding (training redraws the guide's phase every step)
        mri["guide_val_offset"] = int(g) // 2
    name = cell_name(r, model, g)
    run = f"{ANATOMY}_PDFS_from_PD_{name}" if spec["guided"] else f"{ANATOMY}_PDFS_{name}"
    cfg = {
        "task": spec["task"],
        "experiment": {"name": f"{run}_{run_tag()}"},
        "model": json.loads(json.dumps(model_block)),
        "paths": {"save_dir": f"trained_nets/guided_recon/{ANATOMY}/{run_tag()}/{name}",
                  "ckpt": None},
        "data": {"train": dict(_data("train", base["data"]["train"], pad), **(spec.get("data") or {})),
                 "val": dict(_data("val", base["data"]["val"], pad), **(spec.get("data") or {}))},
        "training": training,
        "mri": mri,
        "optimizer": base["optimizer"],
        "scheduler": base["scheduler"],
        "wandb": {"project": WANDB_PROJECT_SB if spec["task"] == "i2sb_recon" else WANDB_PROJECT,
                  "id": None},
    }
    if speed.get("params"):
        cfg["model"]["params"].update(speed["params"])
    if SUPPORT_MASK:
        for split in ("train", "val"):
            if cfg["data"][split].get("target") != "sense":
                raise ValueError(f"--support-mask needs the offline SENSE target (its maps' "
                                 f"support is the mask); {name} has target "
                                 f"{cfg['data'][split].get('target')!r}")
            cfg["data"][split]["organ_mask_source"] = "smaps"
    if spec.get("model_params"):
        # a cell's own params on top of the grid's model block (model=None takes that block)
        cfg["model"]["params"].update(spec["model_params"])
        if spec.get("model_comment"):
            cfg["model"]["_comment"] = spec["model_comment"]
    mp = cfg["model"]["params"]
    if (TRIM_DEAD and cfg["model"]["type"] in TRIM_DEAD_TYPES and "trim_dead" not in mp
            and not (cfg["model"]["type"] == "MGLPDSNet" and not isinstance(mp.get("K"), int))):
        mp["trim_dead"] = True                      # MGLPDSNet: the plain stack only
    if spec.get("transfer"):
        # the frozen guide transfer: the pretrained cell's best-validation weights
        ct = spec["transfer"]
        cfg["model"]["params"]["guide_transfer"] = {
            "params": dict(MODELS[ct]["model"]["params"]),
            "ckpt": f"trained_nets/guided_recon/{ANATOMY}/{run_tag()}/{cell_name(r, ct, g)}/"
                    f"net_bestval.ckpt"}
    if spec.get("acs_transfer"):
        # the frozen ACS-calibrated second guide: the transfer run's best-validation weights,
        # and the measurement's ACS as the transfer was trained on it (cfg["mri"])
        act = spec["acs_transfer"]
        cfg["model"]["params"]["acs_guide"] = {
            "ckpt": f"trained_nets/guided_recon/{ANATOMY}/{run_tag()}/{act}/net_bestval.ckpt",
            "params": dict(ACS_TRANSFER_NETS[act]),
            "acs_lines": mri.get("acs_lines"), "center_frac": mri.get("center_frac")}
    if spec.get("guide_net"):
        # the two-stage control's frozen guide net: the stage-1 cell's model block and its
        # best-validation weights at the same R / R_g, and the guide maps it was trained with
        gn = spec["guide_net"]
        if int(g) <= 1 or not mri.get("guide_acs_lines"):
            raise ValueError(f"{model}: guide_net needs an accelerated guide with its ACS")
        gblock = MODELS[gn]["model"] or grid[MODELS[gn]["grid_base"]]["model"]
        cfg["model"]["params"]["guide_net"] = {
            "model": json.loads(json.dumps(gblock)),
            "ckpt": f"trained_nets/guided_recon/{ANATOMY}/{run_tag()}/{cell_name(r, gn, g)}/"
                    f"net_bestval.ckpt",
            "guide_acs_lines": mri["guide_acs_lines"], "online_smaps": mri.get("online_smaps"),
            "online_smaps_kws": dict(mri.get("online_smaps_kws") or {})}
    if spec.get("acs_cal"):
        # the per-scan ACS gain on the target's K (GuideSplitNet acs_cal): the ACS as cfg["mri"]
        cfg["model"]["params"]["acs_cal"] = dict(
            spec["acs_cal"], acs_lines=mri.get("acs_lines"), center_frac=mri.get("center_frac"))
    if TRAIN_RECIPE == "sljiva":
        cfg["optimizer"] = dict(cfg["optimizer"], params=dict(
            cfg["optimizer"]["params"], lr=SLJIVA_RECIPE["lr"]))
        cfg["scheduler"] = dict(cfg["scheduler"], params=dict(
            cfg["scheduler"]["params"], eta_min=SLJIVA_RECIPE["eta_min"]))
    elif TRAIN_RECIPE == "grid":
        # ONE grid LR for every cell: the lpdsnet template's (5e-4, which the varnet template
        # shares). The mggrouplpds template LGGS is built from carries the grid's group-attention
        # LR, 2e-4 -- inherited as is, LGGS trained at a different LR from everything else.
        lr = grid["lpdsnet"]["optimizer"]["params"]["lr"]
        cfg["optimizer"] = dict(cfg["optimizer"], params=dict(cfg["optimizer"]["params"], lr=lr))
    else:
        raise ValueError(f"TRAIN_RECIPE must be 'grid' or 'sljiva', got {TRAIN_RECIPE!r}")
    # a cell's OWN recipe (sbunet_inv: I2SB-Inversion's; the transfer nets) beats the shared one
    if spec.get("optimizer"):
        cfg["optimizer"] = json.loads(json.dumps(spec["optimizer"]))
    if spec.get("scheduler"):
        cfg["scheduler"] = json.loads(json.dumps(spec["scheduler"]))
    if spec["task"] == "contrast_transfer":
        keep = ("noise_std", "noise_dist", "val_noise_std", "val_seed", "metric_range")
        cfg["training"] = dict({k: training[k] for k in keep if k in training},
                               **spec["training"])
    if spec["task"] == "i2sb_recon":
        start = spec.get("x1_source", X1_SOURCE)
        tau, tau_ref, _ = bridge_tau(start, r)
        if TAU_OVERRIDE is not None:
            tau = float(TAU_OVERRIDE)                   # tau_ref only matters for x1_rms
        cfg["model"]["params"]["tau"] = tau             # BridgeTGVN checks it matches i2sb
        cfg["training"]["loss_type"] = "complex-mse"
        cfg["i2sb"] = {**SCHEDULE, "tau": tau, "deterministic": False, "posterior": "ddpm",
                       "x1_source": start, "x0_source": "operator",
                       "tau_scale": TAU_SCALE, "tau_ref": tau_ref,
                       **I2SB_VAL, **I2SB_DC, **I2SB_SUPPORT}
        cfg["i2sb"].update(spec.get("i2sb") or {})
        if SUPPORT_MASK:
            # the support at INFERENCE too: every x0 prediction of the sampler times the hard
            # support of the operator's own ESPIRiT eigenvalues > 0.9 (test-time computable)
            cfg["i2sb"]["support_thresh"] = I2SB_SUPPORT["support_thresh"]
    return cfg


def cells(accels=ACCELS, models=DEFAULT_MODELS, guide_accels=GUIDE_ACCELS):
    out = []
    for r in accels:
        for m in models:
            for g in (guide_accels if MODELS[m]["guided"] else (1,)):
                if (r, m, g) not in out:
                    out.append((r, m, g))
    return out


def config_path(root, r, model, g):
    return os.path.join(root, ANATOMY, "guided", f"{cell_name(r, model, g)}.json")


def _write_config():
    """training/config_io.py::write_config, loaded BY PATH (as make_mg_recon_configs.py does):
    it spells floats so yaml.safe_load -- how train.py reads configs -- gets numbers back
    (json.dump's `1e-06` loads as the STRING '1e-06'), and refuses a config that would not
    round-trip. By path, because `import training...` would run training/__init__.py
    (torchvision)."""
    import importlib.util
    p = os.path.join(REPO, "training", "config_io.py")
    spec = importlib.util.spec_from_file_location("_immap_config_io", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.write_config


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="config")
    p.add_argument("--accels", nargs="*", type=int, default=list(ACCELS))
    p.add_argument("--models", nargs="*", choices=list(MODELS), default=list(DEFAULT_MODELS))
    p.add_argument("--guide-accels", nargs="*", type=int, default=list(GUIDE_ACCELS),
                   help="guide (PD) accelerations for the guided models; 1 = fully sampled")
    p.add_argument("--list-cells", action="store_true",
                   help="print 'index<TAB>R<TAB>model<TAB>guide R<TAB>name<TAB>tau file' "
                        "and exit (tau file: a bridge cell's calibration path, else '-')")
    p.add_argument("--noise", choices=list(NOISE_PRESETS), default="vlow",
                   help="added TRAINING noise: grid U[0.01, 0.02], low U[0, 0.01], "
                        "vlow U[0, 0.001], none; "
                        "validation adds none (VAL_NOISE_STD); non-grid presets get their own "
                        "run tag")
    p.add_argument("--support-mask", action="store_true",
                   help="restrict the training loss and the val metrics to the offline maps' "
                        "support (SUPPORT_MASK); the run tag gets '_supp'")
    p.add_argument("--tau", type=float, default=None,
                   help="one bridge tau for every i2sb cell (no per-start calibration); the cell "
                        "names get a _tau<value> suffix")
    args = p.parse_args()
    global TAU_OVERRIDE, NOISE, SUPPORT_MASK
    TAU_OVERRIDE = args.tau
    NOISE = args.noise
    SUPPORT_MASK = bool(args.support_mask)
    write_config = _write_config()

    todo = cells(args.accels, args.models, args.guide_accels)
    if args.list_cells:
        for i, (r, m, g) in enumerate(todo):
            print(f"{i}\tR{r}\t{m}\tg{g}\t{cell_name(r, m, g)}\t"
                  f"{bridge_tau_path(r, m) or '-'}")
        return
    for r in sorted({c[0] for c in todo}):
        grid = grid_cells(r, [MODELS[m]["grid_base"] for _, m, _ in todo])
        for rr, m, g in todo:
            if rr != r:
                continue
            cfg = make_config(r, m, g, grid)
            path = config_path(args.out, r, m, g)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            write_config(cfg, path)
            extra = ""
            if cfg["task"] == "i2sb_recon":
                cal = TAU_OVERRIDE is not None or bridge_tau(cfg["i2sb"]["x1_source"], r)[2]
                extra = (f" x1={cfg['i2sb']['x1_source']} tau={cfg['i2sb']['tau']:g} "
                         f"tau_scale={cfg['i2sb']['tau_scale']} tau_ref={cfg['i2sb']['tau_ref']}"
                         + ("" if cal else " (UNCALIBRATED: zero-filled fallback)"))
            print(f"{path}: {cfg['task']} {cfg['model']['type']} R={r} guide_R={g} "
                  f"lr={cfg['optimizer']['params']['lr']}{extra}")


if __name__ == "__main__":
    main()
