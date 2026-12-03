#!/bin/bash
# The two follow-ups to the 0.5M ACS-calibrated contrast transfer (scripts/acs_transfer.py), side by
# side on one GPU, on the same cached slices, metrics and checkpoints as act_base / act_code:
#   act_unet   --method regress --arch unet: one full-resolution UNet, width 32 x 4 levels (~1.9M)
#   act_i2sb   --method i2sb: an I2SB bridge from the guide (one ACS-fitted complex gain) to PDFS,
#              a small ADM UNet (~4.5M) on [x_t, x1, x_acs, w_acs]; tau by the gap rule
# Since 2026-12-03 both train with --norm mask (the default): their scales come from the slice's
# anatomy, the same for a training crop as for the full validation slice. The first act_i2sb
# (whole-image scales per crop) trained down while its val PSNR went negative. The runs are named
# act_unet_m / act_i2sb_m so --resume does not pick up the norm "image" act_unet / act_i2sb.
# Each stops 15 min before the time limit with a resumable net.ckpt; continue with
#     RESUME=1 sbatch --export=ALL bigpurple/acs_transfer_nets.sbatch
# Step 0 (the baselines) is skipped: acs_transfer.sbatch printed it, and resuming skips it anyway.
# SCRIPT=<path> runs another copy of acs_transfer.py (e.g. a scratch one).
#SBATCH --job-name=acs-transfer-nets
#SBATCH --partition=a100_long,radiology
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=10:00:00
#SBATCH --chdir=/gpfs/scratch/ee2178/ImMAP
#SBATCH --output=/gpfs/scratch/ee2178/ImMAP/bigpurple/logs/%x_%j.out
#SBATCH --error=/gpfs/scratch/ee2178/ImMAP/bigpurple/logs/%x_%j.err
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate env
export PYTHONNOUSERSITE=1 IMMAP_CLUSTER=bigpurple OMP_NUM_THREADS=4
SCRIPT="${SCRIPT:-scripts/acs_transfer.py}"
RUN=trained_nets/guided_recon/knee/s4_noise-vlow_supp/ncsr_lpds_R8_g1
CACHE=/gpfs/scratch/ee2178/ImMAP/.claude_bench/acs_transfer_cache.pt
LOGS=/gpfs/scratch/ee2178/ImMAP/bigpurple/logs

LEFT="$(squeue -h -j "${SLURM_JOB_ID}" -o %L)"
LEFT_S="$(python -c "
import sys; s = sys.argv[1]; d = 0
if '-' in s: d, s = s.split('-'); d = int(d)
p = [int(x) for x in s.split(':')]
p = [0] * (3 - len(p)) + p
print(d * 86400 + p[0] * 3600 + p[1] * 60 + p[2])" "${LEFT}")"
DEADLINE=$(( $(date +%s) + LEFT_S - 900 ))
echo "[acs-transfer-nets] ${LEFT} left: trainings stop at $(date -d @${DEADLINE} +%H:%M); RESUME=${RESUME:-0}"

# --sigma / --eps: the ratio transfer step 0 picked (sigma 2, eps 0.01), so step 0 is not re-run
COMMON=(--cache $CACHE --sigma 2 --eps 0.01 --skip-baselines --resume --deadline $DEADLINE)
python "${SCRIPT}" $RUN "${COMMON[@]}" --name act_unet_m --method regress --arch unet \
    --width 32 --levels 4 > $LOGS/acs-transfer-nets_${SLURM_JOB_ID}_unet.out 2>&1 &
python "${SCRIPT}" $RUN "${COMMON[@]}" --name act_i2sb_m --method i2sb --sb-start guide \
    > $LOGS/acs-transfer-nets_${SLURM_JOB_ID}_i2sb.out 2>&1 &
wait
tail -n 12 $LOGS/acs-transfer-nets_${SLURM_JOB_ID}_unet.out $LOGS/acs-transfer-nets_${SLURM_JOB_ID}_i2sb.out
