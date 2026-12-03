#!/bin/bash
# The I2SB contrast transfer (scripts/acs_transfer.py --method i2sb) with a ~0.6M regressor: the
# fastMRI NormUnet (8 channels, 4 pools) with the bridge step by FiLM (models/contrast_transfer.py
# StepNormUnet), on [x_t, x1 = c w, x_acs, w_acs] (in-anatomy scales, --norm mask). The trained
# regression transfers (act_base 0.5M, act_unet 1.9M) stop at the same place, so capacity is not
# what limits them; this tests a light bridge. The NormUnet normalizes by its input's own
# statistics (and InstanceNorms), so it trains on WHOLE slices (--crop 640), batch 16.
# Stops 15 min before the time limit with a resumable net.ckpt; continue with
#     sbatch bigpurple/acs_transfer_nu.sbatch      (--resume is always on)
# SCRIPT=<path> runs another copy of acs_transfer.py.
#SBATCH --job-name=acs-transfer-nu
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
echo "[acs-transfer-nu] ${LEFT} left: trainings stop at $(date -d @${DEADLINE} +%H:%M)"

# --sigma / --eps: the ratio transfer step 0 picked (sigma 2, eps 0.01), so step 0 is not re-run
python "${SCRIPT}" $RUN --cache $CACHE --sigma 2 --eps 0.01 --skip-baselines --resume \
    --deadline $DEADLINE --name act_i2sb_nu --method i2sb --sb-start guide --sb-arch normunet \
    --nu-chans 8 --nu-pools 4 --crop 640 --batch 16 \
    > $LOGS/acs-transfer-nu_${SLURM_JOB_ID}.out 2>&1
tail -n 15 $LOGS/acs-transfer-nu_${SLURM_JOB_ID}.out
