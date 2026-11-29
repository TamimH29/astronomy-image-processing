"""Person 2: run_batch tests (worker-count invariance and error handling)."""
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits

from astro_pipeline import detection, io_fits, parallel
from astro_pipeline.interfaces import DetectionParams
from astro_pipeline.parallel import run_batch


def _write_image(path, seed, shape=(96, 128), n_sources=4):
    rng = np.random.default_rng(seed)
    h, w = shape
    img = 100 + 0.02 * np.arange(w)[None, :] + rng.normal(0, 1.0, shape)
    yy, xx = np.mgrid[0:h, 0:w]
    for _ in range(n_sources):
        x, y = rng.uniform(15, w - 15), rng.uniform(15, h - 15)
        img += 60 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 2.0 ** 2))
    fits.PrimaryHDU(img.astype(np.float32)).writeto(str(path), overwrite=True)


@pytest.fixture(scope="module")
def fits_files(tmp_path_factory):
    d = tmp_path_factory.mktemp("batch")
    paths = []
    for i in range(6):
        p = d / f"img_{i:02d}.fits"
        _write_image(p, seed=i)
        paths.append(str(p))
    return paths


@pytest.mark.parametrize("tile_size", [None, 40])
def test_worker_count_invariance(fits_files, tile_size):
    params = DetectionParams()
    baseline = run_batch(fits_files, params, 1, tile_size)
    # guard against a vacuous test: the images must contain detections
    assert sum(len(v) for v in baseline.values()) > 0
    for workers in (2, 4):
        assert run_batch(fits_files, params, workers, tile_size) == baseline


def test_matches_direct_process_image(fits_files):
    params = DetectionParams()
    result = run_batch(fits_files, params, 1, 40)
    for path in fits_files:
        image = io_fits.read_fits(path)
        assert result[image.image_id] == detection.process_image(
            image, params, 40)


@pytest.mark.parametrize("depth", [1, 2, 20])
def test_prefetch_matches_sequential_catalog(fits_files, depth):
    params = DetectionParams()
    assert run_batch(fits_files, params, 1, 40, prefetch=depth) == run_batch(
        fits_files, params, 1, 40)


def test_prefetch_overlaps_reads_with_bounded_lookahead(monkeypatch):
    paths = ["first", "second", "third", "fourth"]
    caller = threading.get_ident()
    processing_started = threading.Event()
    third_read = threading.Event()
    fourth_read = threading.Event()
    reader_threads = set()
    processed = []

    def read(path, *, mask_zero_border):
        reader_threads.add(threading.get_ident())
        assert mask_zero_border
        if path == "third":
            assert processing_started.wait(timeout=5)
            third_read.set()
        if path == "fourth":
            fourth_read.set()
        return SimpleNamespace(image_id=path)

    def process(image, params, tile_size):
        assert threading.get_ident() == caller
        if image.image_id == "first":
            processing_started.set()
            assert third_read.wait(timeout=5)
            assert not fourth_read.is_set()
        processed.append(image.image_id)
        return []

    monkeypatch.setattr(io_fits, "read_fits", read)
    monkeypatch.setattr(detection, "process_image", process)
    run_batch(paths, DetectionParams(), 1, mask_zero_border=True, prefetch=2)
    assert processed == paths
    assert len(reader_threads) == 1 and caller not in reader_threads


def test_keys_sorted_and_input_order_irrelevant(fits_files):
    params = DetectionParams()
    forward = run_batch(fits_files, params, 2)
    backward = run_batch(list(reversed(fits_files)), params, 2)
    assert list(forward) == sorted(forward)
    assert forward == backward


def test_empty_batch():
    assert run_batch([], DetectionParams(), 4) == {}


@pytest.mark.parametrize(("workers", "prefetch"), [(1, 0), (1, 2), (2, 0)])
def test_bad_file_names_the_path(fits_files, tmp_path, workers, prefetch):
    bad = tmp_path / "broken.fits"
    bad.write_bytes(b"this is not a FITS file")
    with pytest.raises(RuntimeError, match="broken.fits"):
        run_batch(fits_files[:2] + [str(bad)], DetectionParams(), workers, prefetch=prefetch)


@pytest.mark.parametrize("workers", [1, 2])
def test_duplicate_image_id_raises(tmp_path, workers):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    paths = []
    for sub in ("a", "b"):
        p = tmp_path / sub / "same.fits"
        _write_image(p, seed=1)
        paths.append(str(p))
    with pytest.raises(ValueError, match="duplicate image_id"):
        run_batch(paths, DetectionParams(), workers)


def test_duplicate_paths_raise(fits_files):
    with pytest.raises(ValueError, match="duplicate paths"):
        run_batch([fits_files[0], fits_files[0]], DetectionParams(), 1)


@pytest.mark.parametrize("workers", [0, -1, 1.5, True])
def test_invalid_worker_count(fits_files, workers):
    with pytest.raises(ValueError, match="n_workers"):
        run_batch(fits_files, DetectionParams(), workers)


@pytest.mark.parametrize(("workers", "prefetch"), [(1, -1), (1, True), (1, 1.5), (2, 2)])
def test_invalid_prefetch_configuration(fits_files, workers, prefetch):
    with pytest.raises(ValueError, match="prefetch"):
        run_batch(fits_files, DetectionParams(), workers, prefetch=prefetch)


def test_thread_env_is_restored(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    import os
    with parallel._single_threaded_env():
        assert os.environ["OMP_NUM_THREADS"] == "1"
        assert os.environ["MKL_NUM_THREADS"] == "1"
    assert os.environ["OMP_NUM_THREADS"] == "7"
    assert "MKL_NUM_THREADS" not in os.environ
