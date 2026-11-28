#!/usr/bin/env bash
# Compare the three production tiers using unprofiled wall-clock time only.
# Set GPU_WORKERS=1 and GPU_PREFETCH=2 to read two frames ahead on the GPU tier.
set -eo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
INPUT_DIR="${INPUT_DIR:-$PROJECT_DIR/100_image_real/sdss_frames}"
RESULTS_DIR="${RESULTS_DIR:-$PROJECT_DIR/benchmarks/results/wall-clock-$(date +%Y%m%d-%H%M%S)-$$}"
REPEATS="${REPEATS:-5}"

# Activate the desired Python/CUDA environment before running this script.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUPY_CACHE_DIR="${CUPY_CACHE_DIR:-$PROJECT_DIR/benchmarks/results/local-cuda12/cupy-cache}"

gpu_args=()
if [[ -n "${GPU_WORKERS:-}" ]]; then
    gpu_args+=(--gpu-workers "$GPU_WORKERS")
fi
if [[ -n "${GPU_PREFETCH:-}" ]]; then
    gpu_args+=(--gpu-prefetch "$GPU_PREFETCH")
fi

python -u final_scripts/compare_performance_nsys.py --wall-clock-only \
    --input "$INPUT_DIR" --tile-size 1024 --repeats "$REPEATS" \
    --results-dir "$RESULTS_DIR" "${gpu_args[@]}"
