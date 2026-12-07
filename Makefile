PYTHON ?= python3
COMPUTE_SANITIZER ?= compute-sanitizer
TSAN_CXX ?= g++

.PHONY: memcheck racecheck threadsanitizer

# On Vista, activate the project environment in a Slurm compute allocation.
# Set COMPUTE_SANITIZER to its full path if it is missing from PATH.
# Checks CUDA kernels and threaded callers by default. Set RACECHECK_TESTS to
# pytest paths or node IDs to check other cases, including spawned workers.
racecheck:
	"$(PYTHON)" scripts/run_sanitizers.py racecheck --compute-sanitizer "$(COMPUTE_SANITIZER)" $(RACECHECK_TESTS)

# Checks the GPU tests. MEMCHECK_ARGS can also supply FITS inputs and a results directory.
memcheck:
	"$(PYTHON)" scripts/run_sanitizers.py memcheck --compute-sanitizer "$(COMPUTE_SANITIZER)" $(MEMCHECK_ARGS)

# Requires Linux, GCC with libtsan, CMake, and pybind11 in the Python environment.
# On Vista, load gcc/14.2.0. Override the compiler with TSAN_CXX if needed.
# Use sbatch --propagate=NONE on Vista to avoid inheriting the login memory limit.
threadsanitizer:
	"$(PYTHON)" scripts/run_sanitizers.py threadsanitizer --cxx "$(TSAN_CXX)"
