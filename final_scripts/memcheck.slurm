#!/bin/bash -l
# Submit from the checkout root with sbatch final_scripts/memcheck.slurm.
# INPUT_DIR overrides the bundled SDSS and synthetic inputs with one FITS dataset.
# VENV and COMPUTE_SANITIZER override the environment and sanitizer paths.
#SBATCH -J astro_memcheck
#SBATCH -o slurm-%x_%j.out
#SBATCH -p gh
#SBATCH -A TRA25006
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH -t 01:00:00

set -eo pipefail
: "${SLURM_JOB_ID:?Submit this script with sbatch on Vista}"
cd "${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR is required}"

results_dir="${RESULTS_DIR:-$WORK/astro-test/memcheck-$SLURM_JOB_ID}"
input_args=(--input "$PWD/100_image_real/sdss_frames" --input "$PWD/100_image_synth")
if [[ -n "${INPUT_DIR:-}" ]]; then
    input_args=(--input "$INPUT_DIR")
fi

module reset
source final_scripts/setup_env.sh
module load python3
source "${VENV:-$WORK/venvs/astro-pipeline}/bin/activate"
if [[ -z "${COMPUTE_SANITIZER:-}" ]] && ! command -v compute-sanitizer >/dev/null; then
    cuda_dir=$(dirname "$(dirname "$(command -v nvcc)")")
    COMPUTE_SANITIZER="$cuda_dir/compute-sanitizer/compute-sanitizer"
fi
sanitizer="${COMPUTE_SANITIZER:-compute-sanitizer}"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
printf 'Node: %s\nResults: %s\n' "$(hostname)" "$results_dir"
"$sanitizer" --version
nvidia-smi --query-gpu=name,driver_version --format=csv
exec python -u scripts/run_sanitizers.py memcheck --compute-sanitizer "$sanitizer" \
    --results-dir "$results_dir" "${input_args[@]}"
