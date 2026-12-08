# knee R=8, fully-sampled PD guide (g1): GuideSplit (online ESPIRiT maps, the DualCDL prior settings;
# the best g1 run) against TGVN with its OWN learned coil maps -- two guided nets that score within
# ~0.1 dB on validation, and whose remaining failures we expect to come from the coil maps.
#
# Plus TGVN on the same online ESPIRiT maps GuideSplit uses (tgvn_c6_R8_g1), ~0.5 dB below both.
#
#   Zero-filled | Guide (PD) | TGVN ESPIRiT maps | TGVN own maps | GuideSplit | Ground truth
#
# Dump (bigpurple):
#   RUNS_ROOT=trained_nets/guided_recon/knee/s4_noise-vlow_supp \
#     ONLY="guide_split_ms32_dualcdl_R8_g1 tgvn_c6_ownmaps_R8_g1 tgvn_c6_R8_g1" \
#     sbatch --export=ALL bigpurple/guided_recon_dump.sbatch
# Rows are written by scripts/gs_vs_tgvn_report.py (rows/gs_vs_tgvn_ownmaps_R8.json): a typical
# slice, each net's biggest win over the other, and the slice both do worst on -- with
# file1001173:22-24 excluded (--exclude): their ESPIRiT support reaches far into streaky
# background on both sides, so the scoring mask is visibly wrong there.
# Figure: python figures/make_figure.py figures/configs/gs_vs_tgvn_ownmaps_R8.py

import os

DUMP_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "..", "..", "trained_nets", "guided_recon", "knee", "s4_noise-vlow_supp")

COLUMNS = [("Zero-filled", "@zero_filled"),
           ("Guide (PD)", "@guide"),
           ("TGVN ESPIRiT maps", "tgvn_c6_R8_g1"),
           ("TGVN", "tgvn_c6_ownmaps_R8_g1"),
           ("GuideSplit", "guide_split_ms32_dualcdl_R8_g1"),
           ("Ground truth", None)]

ROWS = []

STATUS_METRIC = "psnr"
ZOOM_W = ZOOM_H = 48
BRIGHTNESS = 1.3
# The stored knee slices are upside down (tibia on top); show them the standard way round.
FLIP = "ud"
