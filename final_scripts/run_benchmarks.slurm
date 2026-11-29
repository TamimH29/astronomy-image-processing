#!/bin/bash -l
# Submit from the checkout root: sbatch final_scripts/run_benchmarks.slurm
# GPU_WORKERS and GPU_PREFETCH select the GPU process count and read-ahead depth.
# INPUT_DIR, RESULTS_DIR, and REPEATS can override the workload and output.
#SBATCH -J astro_full_tuned
#SBATCH -o slurm-%x_%j.out
#SBATCH -p gh
#SBATCH -A TRA25006
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 72
#SBATCH -t 08:00:00

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR is required}"
: "${SCRATCH:?SCRATCH is required}"

module reset
source final_scripts/setup_env.sh
source "$SCRATCH/miniforge3/etc/profile.d/conda.sh"
conda activate "$SCRATCH/conda-envs/astronomy-cuda12-vista"

export GPU_WORKERS="${GPU_WORKERS:-1}"
export GPU_PREFETCH="${GPU_PREFETCH:-1}"
export CUPY_CACHE_DIR="${CUPY_CACHE_DIR:-$SCRATCH/conda-envs/.astronomy-cuda12-vista-cupy}"
results_root="${RESULTS_ROOT:-$PWD/benchmarks/results}"
export RESULTS_DIR="${RESULTS_DIR:-$results_root/vista-full-tuned-${SLURM_JOB_ID:?}}"

printf 'GPU workers=%s, prefetch depth=%s\n' "$GPU_WORKERS" "$GPU_PREFETCH"
printf 'Results directory: %s\n' "$RESULTS_DIR"
exec bash final_scripts/run_benchmarks.sh
