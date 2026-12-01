#!/bin/bash
# Monte Carlo job for the HTW HPC (SLURM, CPU only).
# One array task = one job seed = --runs runs, saved in chunks of 10,000.
#
# Submit from ~/sisl_code on the head node, e.g. the first 250,000 north runs:
#   sbatch --array=0 hpc/mc_job.sh --scenario north --runs 250000
# then nine more, at most two at the same time (%2 = 32 CPUs):
#   sbatch --array=1-9%2 hpc/mc_job.sh --scenario north --runs 250000
# Everything after the script name goes to mc_run.py (e.g. --ego-dist 26 41).
#
# Optional third task: submit with --export=ALL,EXTRA_TASK=1. Each task then checks at its start
# whether a node has at least 32 idle CPUs. If yes, the array may run 3 tasks at once (the extra
# task takes 16, at least 16 stay free for GPU jobs); if not, back to 2. Running tasks are never stopped.
#
#SBATCH --job-name=mc
#SBATCH --cpus-per-task=16          # 16 SLURM CPUs = 8 physical cores
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00           # generous upper limit; a 250k task needs ~3 h
#SBATCH --nice=100                  # other people's jobs go first
#SBATCH --output=/scratch/%u/project/logs/mc_%A_%a.out   # %u user, %A job, %a array task
# CPU only: never --gres, -G or --cpus-per-gpu

set -eo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""

source /etc/profile.d/conda.sh
conda activate simulation-mc
cd "$HOME/sisl_code"

echo "task $SLURM_ARRAY_TASK_ID on $(hostname), code $(git log -1 --oneline)"

if [[ "${EXTRA_TASK:-0}" == 1 && -n "${SLURM_ARRAY_JOB_ID:-}" ]]; then
    # most idle CPUs on any single node (sinfo %C = allocated/idle/other/total)
    max_idle=$(sinfo -h -N -o "%C" | awk -F/ '{print $2}' | sort -n | tail -1 || echo 0)
    if (( ${max_idle:-0} >= 32 )); then limit=3; else limit=2; fi
    scontrol update JobId="$SLURM_ARRAY_JOB_ID" ArrayTaskThrottle="$limit" \
        && echo "max idle CPUs on a node: $max_idle -> at most $limit tasks at once" \
        || echo "could not change the task limit (keeps the old one)"
fi
python mc_run.py \
    --seed "$SLURM_ARRAY_TASK_ID" \
    --workers "$SLURM_CPUS_PER_TASK" \
    --out "/scratch/$USER/project/results" \
    "$@"
