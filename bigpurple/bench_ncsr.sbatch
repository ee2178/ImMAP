#!/bin/bash
#
# NCSR-LPDS on an A100 (scripts/bench_ncsr.py): every fused arm checked against the roll path on a
# small grid; how far the one-pass complex kernel and layer checkpointing move the output and the
# gradients at knee size; then one knee-size training step (forward + backward + Adam, 640 x 368,
# the knee cell's params) per ARM over a DEPTH LADDER. An OOM is recorded with the memory reached
# and that arm's deeper K's are skipped. Synthetic inputs; no dataset is read.
#
# Arms: 2real (the fused path before 2026-12-01: two real passes on [re | im] copies), complex
# (one complex pass per apply, in place), and each +ckpt (every layer recomputed in the backward).
# complex+ckpt is the training default (NCSR_LPDS_PARAMS checkpoint_layers=True).
#
#   mkdir -p bigpurple/logs && sbatch bigpurple/bench_ncsr.sbatch
#   KS="30" sbatch --export=ALL bigpurple/bench_ncsr.sbatch                  # the cell's depth only
#   ARMS="roll complex" KS="5" sbatch --export=ALL bigpurple/bench_ncsr.sbatch   # + the roll path
#
# Read the [agree] lines and the [summary] table at the end of the log; the numbers are also in
#   bigpurple/logs/ncsr_bench_<jobid>.json
# A MISMATCH in the check stops the job before timing: send the log.
#
# Knobs (environment variables; defaults in brackets):
#   KS     ["5 10 20 30"]   layers, ascending (30 = the cell)
#   ARMS   ["2real complex 2real+ckpt complex+ckpt"]   roll (~20 s / step at K = 30) on request
#   BATCH  [1]    ITERS [5]    WARMUP [2]
#   EXTRA  [unset]          passed through verbatim, e.g. "--agree-K 10" or "--no-agree"

#SBATCH --partition=radiology
#SBATCH --job-name=ncsr-bench
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=EE2178@nyulangone.org
#SBATCH --chdir=/gpfs/scratch/ee2178/ImMAP
#SBATCH --output=/gpfs/scratch/ee2178/ImMAP/bigpurple/logs/%x_%j.out
#SBATCH --error=/gpfs/scratch/ee2178/ImMAP/bigpurple/logs/%x_%j.err

# No `set -euo pipefail` -- it breaks conda activate (unset $PS1 / $CONDA_SHLVL under -u).

KS="${KS:-5 10 20 30}"
ARMS="${ARMS:-2real complex 2real+ckpt complex+ckpt}"
BATCH="${BATCH:-1}"
ITERS="${ITERS:-5}"
WARMUP="${WARMUP:-2}"
EXTRA="${EXTRA:-}"

# module load anaconda3/gpu/2023.09          # uncomment if conda is not already on PATH
CONDA_BASE="$(conda info --base 2>/dev/null)"
[ -n "$CONDA_BASE" ] || { echo "conda not on PATH -- uncomment the module load line" >&2; exit 1; }
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate env || { echo "conda activate env failed" >&2; exit 1; }
export PYTHONNOUSERSITE=1

IMMAP_ROOT="${IMMAP_ROOT:-$HOME/scratch/ImMAP}"
cd "$IMMAP_ROOT" || { echo "no such dir: $IMMAP_ROOT" >&2; exit 1; }
mkdir -p bigpurple/logs

echo "host   : $(hostname)   $(date '+%F %T')   job ${SLURM_JOB_ID:-local}"
echo "commit : $(git log -1 --format='%h %s' 2>/dev/null)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

python scripts/bench_ncsr.py \
    --arms $ARMS --Ks $KS --batch "$BATCH" --iters "$ITERS" --warmup "$WARMUP" \
    --json "bigpurple/logs/ncsr_bench_${SLURM_JOB_ID:-local}.json" \
    $EXTRA
status=$?
echo "done $(date '+%F %T') (exit $status)"
exit $status
