#!/bin/bash
#
# GUIDED END-TO-END RECON CELLS, fastMRI knee, on BIGPURPLE -- the torch sweep's protocol
# (torch/guided_recon_knee.sbatch: grid recipe, 300k steps, offline SENSE target, per-volume
# normalization, NOISE=vlow) for cells trained here. Added 2026-12-01 for NCSR-LPDS, whose
# comparison runs (LGGS, support-masked) trained on torch:
#
#     0 ncsr_lpds_R8_g1   NCSR-LPDS: Mv 32 value bottleneck, shared guide conv, compiled glue
#                         (~0.59 s / step on an A100, ~19 GB: ~2.5 days for 300k steps)
#   ncsr_lpds_act_R8_g1   the same + a SECOND guide, the PD guide carried into PDFS by the FROZEN
#                         ACS-calibrated transfer act_base (scripts/acs_transfer.py; it must sit
#                         in the run tag's dir): MODELS=ncsr_lpds_act sbatch --export=ALL ...
#
# Compare against trained_nets/guided_recon/knee/s4_noise-vlow_supp/lggs_guide_w_qkrandn_R8_g1
# (port it from torch: scripts/port_runs.py) -- both untied guide keys, both SUPPORT_MASK=1.
#
# Everything else -- config generation, data checks, resume from the run dir, FORCE_RESTART -- is
# bigpurple/guided_i2sb_knee.sbatch, which this runs with its own MODELS (a cell with no bridge
# skips the tau calibration). Keep --array at 0..(number of MODELS - 1).
#
#   mkdir -p bigpurple/logs && sbatch bigpurple/guided_recon_knee.sbatch
#   MODELS="ncsr_lpds lggs_guide_w_qkrandn" sbatch --array=0-1 --export=ALL bigpurple/guided_recon_knee.sbatch
#   SUPPORT_MASK=0 ...                     the unmasked protocol (runs in s4_noise-vlow/)
#   FORCE_RESTART=1 ...                    start over (the old run is moved aside)

#SBATCH --partition=radiology
#SBATCH --job-name=guided-recon
#SBATCH --array=0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=7-00:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=EE2178@nyulangone.org
#SBATCH --chdir=/gpfs/scratch/ee2178/ImMAP
#SBATCH --output=/gpfs/scratch/ee2178/ImMAP/bigpurple/logs/%x_%A_%a.out
#SBATCH --error=/gpfs/scratch/ee2178/ImMAP/bigpurple/logs/%x_%A_%a.err

export MODELS="${MODELS:-ncsr_lpds}"
SM="${SUPPORT_MASK-1}"                   # SUPPORT_MASK=0 for the unmasked protocol
if [ "${SM}" = "1" ]; then export SUPPORT_MASK=1; else unset SUPPORT_MASK; fi
unset TAU                                # recon cells have no bridge
[ -n "${SLURM_ARRAY_TASK_ID}" ] || { echo "[guided-recon] submit as an array job" >&2; exit 1; }
echo "[guided-recon] MODELS=\"${MODELS}\" SUPPORT_MASK=${SUPPORT_MASK:-0}, task ${SLURM_ARRAY_TASK_ID}"
exec bash bigpurple/guided_i2sb_knee.sbatch
