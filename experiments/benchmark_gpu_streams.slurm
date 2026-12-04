#!/bin/bash -l
#SBATCH -J astro_gpu_streams
#SBATCH -A TRA25006
#SBATCH -p gh-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 72
#SBATCH -t 00:12:00

# Submit from the repository root: sbatch experiments/benchmark_gpu_streams.slurm
set -eo pipefail
: "${SLURM_JOB_ID:?Submit this launcher with sbatch}"
repo="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
revision=$(git -C "$repo" rev-parse HEAD)
input=$(cd "${INPUT_DIR:-$repo/100_image_real/sdss_frames}" && pwd)
result_root="${RESULTS_ROOT:-$repo/benchmarks/results}"
mkdir -p "$result_root"
result_root=$(cd "$result_root" && pwd)
results="$result_root/vista-gpu-streams-$SLURM_JOB_ID"
mkdir "$results"
source_root=$(mktemp -d "$SCRATCH/astro-gpu-streams-$SLURM_JOB_ID.XXXXXX")
runner=experiments/benchmark_gpu_streams.py
git -C "$repo" archive "$revision" astro_pipeline native final_scripts/setup_env.sh "$runner" \
    | tar -x -C "$source_root"
cp "$source_root/$runner" "$results/benchmark_gpu_streams.py"
cp "$0" "$results/submitted-script.slurm"
printf '%s\n' "$revision" > "$results/revision.txt"
printf '%s\n' "$SLURMD_NODENAME" > "$results/node.txt"
find "$input" -maxdepth 1 -name '*.fits' -printf '%f\n' | LC_ALL=C sort > "$results/inputs.txt"

module reset
source "$source_root/final_scripts/setup_env.sh"
source "$SCRATCH/miniforge3/etc/profile.d/conda.sh"
conda activate "$SCRATCH/conda-envs/astronomy-cuda12-vista"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$source_root"
export PYTHONDONTWRITEBYTECODE=1
export CUPY_CACHE_DIR="$SCRATCH/conda-envs/.astronomy-cuda12-vista-cupy"

cd "$source_root"
nvidia-smi -L > "$results/gpu.txt"
python "$source_root/$runner" "$input" "$results"
