"""Run CUDA memory and race checks and native CPU race checks."""

import argparse
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
PYTEST = ("-q", "-p", "no:cacheprovider")
ACCURACY_TESTS = "tests/test_accuracy_refinement.py"
NATIVE_TESTS = "tests/test_background_native.py"


def run_checks(prefix, selections, root, env=None):
    status = 0
    for selection in selections:
        command = [*prefix, *PYTEST, *selection]
        result = subprocess.run(command, cwd=root, env=env)
        status = status or result.returncode
    return status


def require_cuda_device():
    subprocess.run([
        sys.executable, "-c",
        "from cupy.cuda.runtime import getDeviceCount; "
        "raise SystemExit(0 if getDeviceCount() else 'A CUDA device is required')",
    ], cwd=ROOT, check=True)


def memcheck(sanitizer, tests, inputs, results_dir):
    require_cuda_device()
    prefix = [sanitizer, "--tool", "memcheck", "--target-processes", "all",
              "--launch-timeout", "150", "--error-exitcode", "86", sys.executable]
    print("Memcheck: GPU tests", flush=True)
    status = run_checks([*prefix, "-m", "pytest", "-s"],
                        [tests or ["tests", "-k", "gpu"]], ROOT)

    for index, input_path in enumerate(inputs, start=1):
        catalog = results_dir / f"catalog-{index}.csv"
        print(f"Memcheck: {input_path} -> {catalog}", flush=True)
        result = subprocess.run([
            *prefix, "-m", "astro_pipeline.run_pipeline", "--input", input_path,
            "--output", str(catalog), "--pipeline-backend", "gpu", "--workers", "1",
            "--prefetch", "1", "--tile-size", "1024",
        ], cwd=ROOT)
        status = status or result.returncode
    return status


def racecheck(sanitizer, tests):
    require_cuda_device()
    prefix = [sanitizer, "--tool", "racecheck", "--racecheck-report", "analysis",
              "--racecheck-detect-level", "info", "--target-processes", "all",
              "--launch-timeout", "150", "--error-exitcode", "86",
              sys.executable, "-m", "pytest"]
    selections = [tests] if tests else [
        ["tests/test_pipeline_gpu.py", "-k", "not process_workers"],
        [ACCURACY_TESTS, "-k", "gpu and concurrent_calls"],
    ]
    return run_checks(prefix, selections, ROOT)


def threadsanitizer(compiler):
    libtsan = subprocess.check_output([compiler, "-print-file-name=libtsan.so"],
                                     text=True).strip()
    if not Path(libtsan).is_absolute() or not Path(libtsan).is_file():
        raise SystemExit(f"{compiler} did not locate libtsan.so. Use GCC with ThreadSanitizer.")

    # CMake places the extension beside the Python source. Build a temporary
    # checkout so regular runs keep their existing native extension.
    with tempfile.TemporaryDirectory(prefix="astro-tsan-", dir=os.environ.get("SCRATCH")) as tmp:
        root = Path(tmp) / "src"
        shutil.copytree(ROOT / "astro_pipeline", root / "astro_pipeline",
                        ignore=shutil.ignore_patterns("__pycache__", "*.so", "*.pyc"))
        shutil.copytree(ROOT / "native", root / "native")
        shutil.copy2(ROOT / "CMakeLists.txt", root)
        (root / "tests").mkdir()
        for test in (NATIVE_TESTS, ACCURACY_TESTS):
            shutil.copy2(ROOT / test, root / test)
        (root / "gen_fits").symlink_to(ROOT / "gen_fits", target_is_directory=True)

        build = Path(tmp) / "build"
        subprocess.run([
            "cmake", "-S", str(root), "-B", str(build), "-DCMAKE_BUILD_TYPE=Debug",
            f"-DCMAKE_CXX_COMPILER={compiler}", f"-DPython_EXECUTABLE={sys.executable}",
            "-DCMAKE_CXX_FLAGS=-O1 -g -fsanitize=thread -fno-omit-frame-pointer",
            "-DCMAKE_MODULE_LINKER_FLAGS=-fsanitize=thread",
        ], check=True)
        subprocess.run(["cmake", "--build", str(build), "--parallel", "3"], check=True)

        env = os.environ.copy()
        env["LD_PRELOAD"] = " ".join(filter(None, [libtsan, env.get("LD_PRELOAD")]))
        env["TSAN_OPTIONS"] = "halt_on_error=0:exitcode=86"
        for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                         "NUMEXPR_NUM_THREADS"):
            env[variable] = "1"
        # Import explicitly so an unloadable instrumented extension fails the run.
        subprocess.run([sys.executable, "-c", "from astro_pipeline import _background_native"],
                       cwd=root, env=env, check=True)
        prefix = [sys.executable, "-m", "pytest"]
        selections = [
            [NATIVE_TESTS, "-k", "reference_and_thread_count_parity or concurrent_native_calls "
             "or worker_failure_joins or medium_fits_catalogs"],
            [ACCURACY_TESTS, "-k", "cpp and (concurrent_calls or process_workers or fitted_blend)"],
        ]
        return run_checks(prefix, selections, root, env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    targets = parser.add_subparsers(dest="target", required=True)
    gpu_memory = targets.add_parser("memcheck")
    gpu_memory.add_argument("--input", action="append", default=[],
                            help="FITS directory or glob for an end-to-end run, repeatable")
    gpu_memory.add_argument("--results-dir", type=Path, help="directory for end-to-end catalogs")
    for target in (gpu_memory, targets.add_parser("racecheck")):
        target.add_argument("--compute-sanitizer", default="compute-sanitizer")
        target.add_argument("tests", nargs="*", help="override the default pytest selection")
    cpu = targets.add_parser("threadsanitizer")
    cpu.add_argument("--cxx", default="g++")
    args = parser.parse_args()

    hostname = socket.gethostname().lower()
    if hostname.startswith("login") and (
        "vista" in hostname.split(".") or os.environ.get("TACC_SYSTEM") == "vista"
    ):
        parser.error("Run this target in a Vista compute allocation via Slurm.")

    try:
        if args.target == "memcheck":
            if args.input and args.results_dir is None:
                gpu_memory.error("--input requires --results-dir")
            results_dir = args.results_dir.resolve() if args.results_dir else None
            return memcheck(args.compute_sanitizer, args.tests, args.input, results_dir)
        if args.target == "racecheck":
            return racecheck(args.compute_sanitizer, args.tests)
        return threadsanitizer(args.cxx)
    except subprocess.CalledProcessError as error:
        print(error, file=sys.stderr)
        return error.returncode
    except OSError as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
