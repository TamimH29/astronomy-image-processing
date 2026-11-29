#!/usr/bin/env bash
# Run the existing TACC performance and accuracy jobs from a WSL Bash shell.
# INPUT_DIR, RESULTS_DIR, and REPEATS have the same role as in the Slurm jobs.
# GPU_WORKERS sets the GPU process count. GPU_PREFETCH sets the FITS read-ahead depth.
set -eo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
INPUT_DIR="${INPUT_DIR:-$PROJECT_DIR/100_image_real/sdss_frames}"
RESULTS_DIR="${RESULTS_DIR:-$PROJECT_DIR/benchmarks/results/benchmark-$(date +%Y%m%d-%H%M%S)-$$}"
REPEATS="${REPEATS:-5}"

# Activate the desired Python/CUDA environment before running this script.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUPY_CACHE_DIR="${CUPY_CACHE_DIR:-$PROJECT_DIR/benchmarks/results/local-cuda12/cupy-cache}"

[[ -d "$INPUT_DIR" ]] || { echo "Input directory not found: $INPUT_DIR" >&2; exit 1; }
performance_gpu_args=()
accuracy_gpu_args=()
if [[ -n "${GPU_WORKERS:-}" ]]; then
    performance_gpu_args+=(--gpu-workers "$GPU_WORKERS")
    accuracy_gpu_args+=(--workers "$GPU_WORKERS")
fi
if [[ -n "${GPU_PREFETCH:-}" ]]; then
    if [[ ! "$GPU_PREFETCH" =~ ^[0-9]+$ ]]; then
        echo "GPU_PREFETCH must be a nonnegative integer" >&2
        exit 2
    fi
    if [[ "$GPU_PREFETCH" =~ [1-9] && "${GPU_WORKERS:-}" != 1 ]]; then
        echo "GPU_PREFETCH requires GPU_WORKERS=1" >&2
        exit 2
    fi
    performance_gpu_args+=(--gpu-prefetch "$GPU_PREFETCH")
    accuracy_gpu_args+=(--prefetch "$GPU_PREFETCH")
fi
nsys --version
python -c 'import numpy, scipy, astropy; import cupy as cp; print("CuPy", cp.__version__, "GPU count:", cp.cuda.runtime.getDeviceCount()); assert cp.cuda.runtime.getDeviceCount() > 0'
mkdir -p "$RESULTS_DIR"

for tier in one_core all_cores_cpu gpu; do
    tier_args=()
    if [[ "$tier" == gpu ]]; then
        tier_args=("${performance_gpu_args[@]}")
    fi
    python -u "final_scripts/compare_performance_${tier}.py" \
        --input "$INPUT_DIR" --tile-size 1024 --repeats "$REPEATS" \
        --results-dir "$RESULTS_DIR/performance-$tier" "${tier_args[@]}" \
        2>&1 | tee "$RESULTS_DIR/performance-$tier.log"
done

for tier in one_core all_cores_cpu gpu; do
    tier_args=()
    if [[ "$tier" == gpu ]]; then
        tier_args=("${accuracy_gpu_args[@]}")
    fi
    python -u "final_scripts/compare_accuracy_${tier}.py" \
        --input "$INPUT_DIR" --tile-size 1024 \
        --results-dir "$RESULTS_DIR/accuracy-$tier" "${tier_args[@]}" \
        2>&1 | tee "$RESULTS_DIR/accuracy-$tier.log"
done

python - "$RESULTS_DIR" <<'PY'
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path('final_scripts').resolve()))
from compare_performance_nsys import _ratio

root = Path(sys.argv[1])
rows = []
for tier in ('one_core', 'all_cores_cpu', 'gpu'):
    with (root / f'performance-{tier}' / 'summary.csv').open() as stream:
        rows.extend(csv.DictReader(stream))
with (root / 'summary.csv').open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
seconds = {row['tier']: float(row['median_wall_s']) for row in rows}
comparison = {
    'median_wall_s': seconds,
    'worker_counts_by_tier': {
        row['tier']: {
            'workers_requested': int(row['workers_requested']),
            'workers_effective': int(row['workers_effective']),
            'pipeline_backend': row['pipeline_backend'],
            'prefetch_depth': int(row['prefetch_depth']),
        }
        for row in rows
    },
    'worker_note': 'Worker counts refer to processes. GPU processes use their default CUDA device.',
    'speedups_from_unprofiled_median_wall_time': {
        'multicore_cpu_vs_single_core_cpu': _ratio(seconds['single_core_cpu'], seconds['multicore_cpu']),
        'multicore_gpu_vs_multicore_cpu': _ratio(seconds['multicore_cpu'], seconds['multicore_gpu']),
        'multicore_gpu_vs_single_core_cpu': _ratio(seconds['single_core_cpu'], seconds['multicore_gpu']),
    },
}
(root / 'comparison.json').write_text(json.dumps(comparison, indent=2) + '\n')
print(json.dumps(comparison, indent=2))
PY

echo "Benchmark and accuracy results: $RESULTS_DIR"
echo "Nsight reports: $RESULTS_DIR/performance-*/profile.nsys-rep"
echo "Speed of Light report: $RESULTS_DIR/performance-gpu/speed-of-light/profile.ncu-rep"
echo "Speed of Light text: $RESULTS_DIR/performance-gpu/speed-of-light/speed_of_light.txt"
echo "Speed of Light coverage/status: $RESULTS_DIR/performance-gpu/speed-of-light/coverage.txt"
