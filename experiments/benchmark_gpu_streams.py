"""Compare the current one-frame GPU path with bounded CUDA stream overlap."""
from time import perf_counter

PROCESS_STARTED = perf_counter()

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
import csv
import ctypes
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import threading

from astro_pipeline import detection, io_fits, parallel
from astro_pipeline.interfaces import DetectionParams
from astro_pipeline.run_pipeline import collect_paths


CASES = {"current": 1, "one-stream": 1, "two-streams": 2}
TILE_SIZE = 1024


def context_address():
    get_context = ctypes.CDLL("libcuda.so.1").cuCtxGetCurrent
    get_context.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    get_context.restype = ctypes.c_int
    context = ctypes.c_void_p()
    status = get_context(ctypes.byref(context))
    if status or context.value is None:
        raise RuntimeError(f"Could not identify the current CUDA context (status {status})")
    return context.value


class StreamBatch:
    """One CUDA context, with one host thread and stream per in-flight frame."""

    def __init__(self, stack, cp, width):
        self.cp = cp
        self.width = width
        self.thread = threading.local()
        self.reader = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        self.compute = stack.enter_context(ThreadPoolExecutor(max_workers=width))

    def process(self, image, params):
        with self.cp.cuda.Device(0):
            if not hasattr(self.thread, "stream"):
                self.thread.stream = self.cp.cuda.Stream(non_blocking=True)
                self.thread.context = context_address()
            stream = self.thread.stream
            with stream:
                sources = detection.process_image(image, params, TILE_SIZE)
            return image.image_id, sources, self.thread.context, stream.ptr

    def run(self, paths, params):
        remaining = iter(paths)
        pending = {}
        results, origin = {}, {}
        contexts, streams = set(), set()

        def read_next():
            path = next(remaining, None)
            return (path, self.reader.submit(io_fits.read_fits, path)) if path else None

        upcoming = read_next()
        while upcoming or pending:
            while upcoming and len(pending) < self.width:
                path, reader = upcoming
                image = reader.result()
                upcoming = read_next()
                pending[self.compute.submit(self.process, image, params)] = path
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for task in finished:
                path = pending.pop(task)
                image_id, sources, ctx, stream = task.result()
                parallel._record(results, origin, image_id, sources, path)
                contexts.add(ctx)
                streams.add(stream)

        return results, contexts, streams


def trial(input_dir, output_dir, case):
    import cupy as cp

    paths = collect_paths(str(input_dir))
    if len(paths) != 100:
        raise ValueError(f"Expected 100 SDSS inputs, found {len(paths)}")
    if cp.cuda.runtime.getDeviceCount() != 1:
        raise RuntimeError("Expected exactly one GPU visible to the benchmark")
    params = DetectionParams(kernel_sigma=1, threshold_sigma=2, min_area=5,
                             pipeline_backend="gpu")
    rows = []
    with ExitStack() as stack:
        batch = None if case == "current" else StreamBatch(stack, cp, CASES[case])
        for phase in ("fresh", "warm"):
            started = PROCESS_STARTED if phase == "fresh" else perf_counter()
            if batch is None:
                results = parallel.run_batch(paths, params, 1, TILE_SIZE, prefetch=1)
                contexts, streams = {context_address()}, {cp.cuda.get_current_stream().ptr}
            else:
                results, contexts, streams = batch.run(paths, params)
            if len(contexts) != 1 or len(streams) != CASES[case] or len(results) != len(paths):
                raise RuntimeError(f"Unexpected context, stream or frame counts for {case}")
            sources = [source for image in sorted(results) for source in results[image]]
            catalog = output_dir / f"{phase}.catalog.csv"
            io_fits.write_catalog(sources, str(catalog))
            elapsed = perf_counter() - started
            with catalog.open("rb") as data:
                digest = hashlib.file_digest(data, "sha256").hexdigest()
            rows.append(dict(case=case, phase=phase, seconds=elapsed, frames=len(results),
                             sources=len(sources), contexts=len(contexts), streams=len(streams),
                             catalog_sha256=digest))
    (output_dir / "timing.json").write_text(json.dumps(rows, indent=2) + "\n")


def benchmark(input_dir, output_dir):
    cases = list(CASES)
    rows = []
    with (output_dir / "trials.csv").open("w", newline="") as stream:
        fields = ("round", "case", "phase", "seconds", "frames", "sources",
                  "contexts", "streams", "catalog_sha256")
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index in range(6):
            offset = index % len(cases)
            for case in cases[offset:] + cases[:offset]:
                result_dir = output_dir / f"round-{index + 1}-{case}"
                result_dir.mkdir()
                print(f"Round {index + 1}/6, {case}", flush=True)
                with (result_dir / "trial.log").open("w") as log:
                    completed = subprocess.run([
                        sys.executable, str(Path(__file__).resolve()), str(input_dir),
                        str(result_dir), "--case", case,
                    ], stdout=log, stderr=subprocess.STDOUT)
                if completed.returncode:
                    raise RuntimeError(f"Trial failed with status {completed.returncode}. "
                                       f"See {result_dir / 'trial.log'}")
                for row in json.loads((result_dir / "timing.json").read_text()):
                    row["round"] = index + 1
                    rows.append(row)
                    writer.writerow(row)
                stream.flush()

    with (output_dir / "summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("case", "phase", "trials", "median_seconds", "min_seconds",
                         "max_seconds", "frames_per_second", "catalog_hashes"))
        for case in cases:
            for phase in ("fresh", "warm"):
                cohort = [row for row in rows if row["case"] == case and row["phase"] == phase]
                wall = [row["seconds"] for row in cohort]
                median = statistics.median(wall)
                writer.writerow((case, phase, len(wall), median, min(wall), max(wall),
                                 cohort[0]["frames"] / median,
                                 len({row["catalog_sha256"] for row in cohort})))
    identical = len({row["catalog_sha256"] for row in rows}) == 1
    print(f"Catalogs byte-identical across all trials: {identical}", flush=True)
    if not identical:
        raise RuntimeError("Catalogs differ. The trial CSV and catalogs were preserved.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--case", choices=CASES)
    args = parser.parse_args()
    if args.case:
        trial(args.input, args.output, args.case)
    else:
        benchmark(args.input, args.output)
