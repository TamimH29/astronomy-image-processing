#!/bin/bash -l
#SBATCH -J astro_cpp_cpu
#SBATCH -A TRA25006
#SBATCH -p gh-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 72
#SBATCH -t 01:00:00

# Submit from the repository root: sbatch experiments/benchmark_cpp_cpu.slurm
# CPP_CONFIGS overrides the process:threads sweep. CPP_THREADS selects a
# single-process sweep instead. Set CPP_REFERENCE_WORKERS=1 for a serial reference.
set -eo pipefail
: "${SLURM_JOB_ID:?Submit this script with sbatch}"
repo="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
input=$(cd "${INPUT_DIR:-$repo/100_image_real/sdss_frames}" && pwd)
result_root="${RESULTS_ROOT:-$repo/benchmarks/results}"
mkdir -p "$result_root"
result_root=$(cd "$result_root" && pwd)
results="$result_root/vista-cpp-cpu-$SLURM_JOB_ID"
repeats="${CPP_REPEATS:-3}"
reference_workers="${CPP_REFERENCE_WORKERS:-72}"
reference_repeats="${CPP_REFERENCE_REPEATS:-$repeats}"
if [[ -n "${CPP_CONFIGS:-}" ]]; then
    read -r -a configs <<< "$CPP_CONFIGS"  # Processes:threads per process.
elif [[ -n "${CPP_THREADS:-}" ]]; then
    read -r -a threads <<< "$CPP_THREADS"
    configs=("${threads[@]/#/1:}")
else
    configs=(
        8:1 16:1 24:1 36:1 48:1 60:1 72:1 84:1 96:1 100:1
        8:2 16:2 24:2 30:2 36:2 42:2 48:2 60:2 72:2
        4:4 8:4 12:4 15:4 18:4 21:4 24:4 30:4 36:4
        2:8 4:8 6:8 8:8 9:8 10:8 12:8 15:8 18:8
    )
fi
[[ "$repeats" =~ ^[1-9][0-9]*$ ]]
[[ "$reference_repeats" =~ ^[1-9][0-9]*$ ]] && (( reference_repeats <= repeats ))
[[ "$reference_workers" =~ ^[1-9][0-9]*$ ]] && (( reference_workers <= 100 ))
(( ${#configs[@]} > 0 ))
declare -A seen
for config in "${configs[@]}"; do
    [[ "$config" =~ ^([1-9][0-9]*):([1-9][0-9]*)$ ]] || exit 2
    (( BASH_REMATCH[1] <= 100 && BASH_REMATCH[2] <= SLURM_CPUS_PER_TASK )) || exit 2
    [[ -z "${seen[$config]}" ]] || exit 2
    seen[$config]=1
done
mkdir "$results"
cp "$0" "$results/submitted-script.slurm"

module load gcc/14.2.0
source "$SCRATCH/miniforge3/etc/profile.d/conda.sh"
conda activate "$SCRATCH/conda-envs/astronomy-cuda12-vista"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
export ASTRO_BACKGROUND_STATS_BACKEND=cpu
export PYTHONDONTWRITEBYTECODE=1

revision=$(git -C "$repo" rev-parse HEAD)
build_root=$(mktemp -d "$SCRATCH/astro-cpp-cpu-$SLURM_JOB_ID.XXXXXX")
mkdir "$build_root/src"
git -C "$repo" archive "$revision" CMakeLists.txt astro_pipeline native | tar -x -C "$build_root/src"
cd "$build_root/src"
printf '%s\n' "$revision" > "$results/revision.txt"
lscpu > "$results/lscpu.txt"
find "$input" -maxdepth 1 -name '*.fits' -printf '%f\n' | LC_ALL=C sort > "$results/inputs.txt"
test "$(wc -l < "$results/inputs.txt")" -eq 100

cmake -S . -B "$build_root/build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="$(command -v g++)" \
    -DPython_EXECUTABLE="$(command -v python)" \
    -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" > "$results/build.log" 2>&1
cmake --build "$build_root/build" --parallel 3 >> "$results/build.log" 2>&1
python -c 'from astro_pipeline import _background_native as native; assert native.API_VERSION == 4'
python -c 'import os; assert len(os.sched_getaffinity(0)) == int(os.environ["SLURM_CPUS_PER_TASK"])'

events=task-clock,context-switches,cpu-migrations,page-faults,cycles,instructions,l1d_cache_refill,l2d_cache_refill,ll_cache_miss_rd
perf stat -x, --no-big-num -e "$events" -o "$results/perf-probe.csv" -- \
    python -c 'sum(range(4000000))' > "$results/perf-probe.log" 2>&1
printf 'backend,round,processes,threads,configured_workers,frames,wall_seconds,catalog_sha256\n' > "$results/trials.csv"

measure() {
    local backend=$1 round=$2 processes=$3 count=$4 label background detection digest
    label=$(printf '%s-r%02d-p%03d-t%03d' "$backend" "$round" "$processes" "$count")
    if [[ "$backend" == cpp ]]; then
        background=cpp
        detection=cpp
    else
        background=numpy
        detection=python
    fi
    printf 'Starting %s on %s\n' "$label" "$(hostname)"
    ASTRO_BACKGROUND_BACKEND="$background" ASTRO_DETECTION_BACKEND="$detection" \
    ASTRO_BACKGROUND_THREADS="$count" ASTRO_DETECTION_THREADS="$count" \
        /usr/bin/time -f '%e' -o "$results/$label.wall" \
        perf stat -x, --no-big-num -e "$events" -o "$results/$label.perf.csv" -- \
        python -m astro_pipeline.run_pipeline --input "$input" --output "$results/$label.catalog.csv" \
            --workers "$processes" --backend cpu --pipeline-backend staged --tile-size 1024 \
            --kernel-sigma 1 --threshold-sigma 2 --min-area 5 > "$results/$label.log" 2>&1 || {
        tail -40 "$results/$label.log"
        return 1
    }
    digest=$(sha256sum "$results/$label.catalog.csv")
    printf '%s,%s,%s,%s,%s,100,%s,%s\n' "$backend" "$round" "$processes" "$count" "$((processes * count))" \
        "$(cat "$results/$label.wall")" "${digest%% *}" >> "$results/trials.csv"
    printf 'Finished %s in %ss\n' "$label" "$(cat "$results/$label.wall")"
}

for ((round=1; round<=repeats; round++)); do
    for ((position=0; position<${#configs[@]}; position++)); do
        index=$position
        if (( round % 2 == 0 )); then
            index=$((${#configs[@]} - position - 1))
        fi
        config=${configs[index]}
        measure cpp "$round" "${config%:*}" "${config#*:}"
    done
    if (( round <= reference_repeats )); then
        measure reference "$round" "$reference_workers" 1
    fi
done

python - "$results" <<'PY'
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

root = Path(sys.argv[1])
groups = defaultdict(list)
with (root / "trials.csv").open() as stream:
    trials = list(csv.DictReader(stream))
for row in trials:
    processes = int(row["processes"])
    threads = int(row["threads"])
    name = f"{row['backend']}-r{int(row['round']):02d}-p{processes:03d}-t{threads:03d}"
    with (root / f"{name}.perf.csv").open() as stream:
        counters = {
            r[2]: (float(r[0]), float(r[4]))
            for r in csv.reader(stream)
            if len(r) >= 5 and r[0] not in ("<not counted>", "<not supported>")
        }
    required = ("task-clock", "context-switches", "cpu-migrations", "page-faults",
                "cycles", "instructions", "l1d_cache_refill", "l2d_cache_refill", "ll_cache_miss_rd")
    row["pmu_min_running_pct"] = min((counters.get(key, (None, 0))[1] for key in required))
    row["pmu_valid"] = int(row["pmu_min_running_pct"] >= 98)
    for key in required:
        row[key] = counters.get(key, (None, 0))[0]
    row["ipc"] = row["instructions"] / row["cycles"] if row["pmu_valid"] and row["cycles"] else None
    groups[row["backend"], processes, threads].append(row)

with (root / "counter-trials.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=trials[0].keys())
    writer.writeheader()
    writer.writerows(trials)

fields = ("backend", "processes", "threads_per_process", "configured_workers",
          "trials", "median_wall_seconds", "frames_per_second",
          "speedup_vs_python_reference", "avg_busy_cores", "median_ipc",
          "min_perf_running_pct", "valid_pmu_trials", "catalog_hashes")
base = statistics.median(float(r["wall_seconds"]) for r in trials if r["backend"] == "reference")
with (root / "summary.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(fields)
    for (backend, processes, threads), rows in sorted(groups.items()):
        wall = statistics.median(float(r["wall_seconds"]) for r in rows)
        ipc = [r["ipc"] for r in rows if r["ipc"] is not None]
        utilization = [r["task-clock"] / (float(r["wall_seconds"]) * 1000)
                       for r in rows if r["task-clock"] is not None]
        writer.writerow((backend, processes, threads, processes * threads, len(rows), wall,
                         100 / wall, base / wall, statistics.median(utilization) if utilization else None,
                         statistics.median(ipc) if ipc else None,
                         min(r["pmu_min_running_pct"] for r in rows), len(ipc),
                         len({r["catalog_sha256"] for r in rows})))
PY
cat "$results/summary.csv"
