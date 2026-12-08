# knee R=8: GuideSplit vs TGVN with its OWN learned coil maps, at both guide settings --
# fully sampled PD guide (g1) and R4 PD guide with 15 ACS lines (g4), side by side.
#
#   Zero-filled | Guide (PD, full) | TGVN own maps g1 | GuideSplit g1 | TGVN own maps g4 | GuideSplit g4 | GT
#
# g1: guide_split_ms32_dualcdl_R8_g1, tgvn_c6_ownmaps_R8_g1 (dumped by bigpurple/guided_recon_dump.sbatch).
# g4: guide_split_joint_sym_glogit_gacs_R8_g4 (joint recon, symmetric, guide maps = online ESPIRiT from
#     the guide's own 15 ACS lines; still training -- best-val checkpoint of 2026-12-08) and
#     tgvn_c6_ownmaps_gacs_R8_g4 (the same R4 + 15-ACS guide). Dumped with the same volumes, slices and
#     seed; the joint run needs a joint_recon eval adapter (scratch wrapper around scripts/dump_eval.py,
#     training/joint_recon.py's _measure/_run), which the repo does not have yet.
# The Guide column is the FULLY sampled PD (from the first named run) -- the g4 nets saw it at R4.
# Rows: the same slices as gs_vs_tgvn_ownmaps_R8 (rows/gs_vs_tgvn_ownmaps_R8_g4.json is a copy).
# Figure: python figures/make_figure.py figures/configs/gs_vs_tgvn_ownmaps_R8_g4.py

import os

DUMP_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "..", "..", "trained_nets", "guided_recon", "knee", "s4_noise-vlow_supp")

COLUMNS = [("Zero-filled", "@zero_filled"),
           ("Guide (PD)", "@guide"),
           ("TGVN g1", "tgvn_c6_ownmaps_R8_g1"),
           ("GuideSplit g1", "guide_split_ms32_dualcdl_R8_g1"),
           ("TGVN g4", "tgvn_c6_ownmaps_gacs_R8_g4"),
           ("GuideSplit g4", "guide_split_joint_sym_glogit_gacs_R8_g4"),
           ("Ground truth", None)]

ROWS = []

STATUS_METRIC = "psnr"
ZOOM_W = ZOOM_H = 48
BRIGHTNESS = 1.3
# The stored knee slices are upside down (tibia on top); show them the standard way round.
FLIP = "ud"
