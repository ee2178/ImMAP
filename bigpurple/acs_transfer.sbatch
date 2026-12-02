#!/bin/bash
# Guide contrast transfer calibrated on the ACS (scripts/acs_transfer.py): collect the slices once
# (cache), step 0 (the no-training baselines), then step 1 twice side by side on the one GPU:
# image loss only (act_base) and image + NCSR code loss (act_code).
#SBATCH --job-name=acs-transfer
#SBATCH --partition=a100_long,radiology
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=10:00:00
#SBATCH --chdir=/gpfs/scratch/ee2178/ImMAP
#SBATCH --output=/gpfs/scratch/ee2178/ImMAP/bigpurple/logs/%x_%j.out
#SBATCH --error=/gpfs/scratch/ee2178/ImMAP/bigpurple/logs/%x_%j.err
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate env
export PYTHONNOUSERSITE=1 IMMAP_CLUSTER=bigpurple
RUN=trained_nets/guided_recon/knee/s4_noise-vlow_supp/ncsr_lpds_R8_g1
CACHE=/gpfs/scratch/ee2178/ImMAP/.claude_bench/acs_transfer_cache.pt
LOGS=/gpfs/scratch/ee2178/ImMAP/bigpurple/logs
python scripts/acs_transfer.py $RUN --cache $CACHE --baselines-only || exit 1
python scripts/acs_transfer.py $RUN --cache $CACHE --name act_base \
    > $LOGS/acs-transfer_${SLURM_JOB_ID}_base.out 2>&1 &
python scripts/acs_transfer.py $RUN --cache $CACHE --name act_code --code-loss 0.1 \
    > $LOGS/acs-transfer_${SLURM_JOB_ID}_code.out 2>&1 &
wait
tail -n 12 $LOGS/acs-transfer_${SLURM_JOB_ID}_base.out $LOGS/acs-transfer_${SLURM_JOB_ID}_code.out
