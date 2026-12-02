#!/bin/bash
# Guide contrast transfer calibrated on the ACS (scripts/acs_transfer.py): collect the slices once
# (cache), step 0 (the no-training baselines), then step 1 twice side by side on the one GPU:
# image loss only (act_base) and image + NCSR code loss (act_code).
#
# Each training stops ~15 min before the job's time limit with a resumable net.ckpt (optimizer and
# crop RNG included); continue where it stopped with
#     RESUME=1 sbatch --export=ALL bigpurple/acs_transfer.sbatch
# (step 0 is skipped then; a run already at --steps only prints its summary and panel).
# SCRIPT=<path> runs another copy of acs_transfer.py (e.g. a scratch one).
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
# 4 CPU threads per training process (two share the job's 8): torch's default is every core of
# the node, which oversubscribed the cgroup and left the GPU at 2% (2026-12-02)
export PYTHONNOUSERSITE=1 IMMAP_CLUSTER=bigpurple OMP_NUM_THREADS=4
SCRIPT="${SCRIPT:-scripts/acs_transfer.py}"
RUN=trained_nets/guided_recon/knee/s4_noise-vlow_supp/ncsr_lpds_R8_g1
CACHE=/gpfs/scratch/ee2178/ImMAP/.claude_bench/acs_transfer_cache.pt
LOGS=/gpfs/scratch/ee2178/ImMAP/bigpurple/logs

# stop 15 min before the job's own limit (whatever --time it was given)
LEFT="$(squeue -h -j "${SLURM_JOB_ID}" -o %L)"
LEFT_S="$(python -c "
import sys; s = sys.argv[1]; d = 0
if '-' in s: d, s = s.split('-'); d = int(d)
p = [int(x) for x in s.split(':')]
p = [0] * (3 - len(p)) + p
print(d * 86400 + p[0] * 3600 + p[1] * 60 + p[2])" "${LEFT}")"
DEADLINE=$(( $(date +%s) + LEFT_S - 900 ))
echo "[acs-transfer] ${LEFT} left: trainings stop at $(date -d @${DEADLINE} +%H:%M); RESUME=${RESUME:-0}"

if [ -z "${RESUME:-}" ]; then
    python "${SCRIPT}" $RUN --cache $CACHE --baselines-only || exit 1
fi
python "${SCRIPT}" $RUN --cache $CACHE --name act_base ${RESUME:+--resume} --deadline $DEADLINE \
    > $LOGS/acs-transfer_${SLURM_JOB_ID}_base.out 2>&1 &
python "${SCRIPT}" $RUN --cache $CACHE --name act_code --code-loss 0.1 ${RESUME:+--resume} \
    --deadline $DEADLINE > $LOGS/acs-transfer_${SLURM_JOB_ID}_code.out 2>&1 &
wait
tail -n 12 $LOGS/acs-transfer_${SLURM_JOB_ID}_base.out $LOGS/acs-transfer_${SLURM_JOB_ID}_code.out
