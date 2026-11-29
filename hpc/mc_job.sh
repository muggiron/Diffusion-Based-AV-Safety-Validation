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
python mc_run.py \
    --seed "$SLURM_ARRAY_TASK_ID" \
    --workers "$SLURM_CPUS_PER_TASK" \
    --out "/scratch/$USER/project/results" \
    "$@"
