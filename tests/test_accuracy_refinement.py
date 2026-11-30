"""Detection acceptance against injected truth, including close and false blends."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from astro_pipeline import background, detection, filtering, io_fits, synthetic
from astro_pipeline.interfaces import DetectionParams, ImageData, Tile

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(params=["python", "cpp", "gpu"])
def engine(request, monkeypatch):
    kind = request.param
    monkeypatch.setenv("ASTRO_BACKGROUND_BACKEND", "cpp" if kind == "cpp" else "numpy")
    monkeypatch.setenv("ASTRO_DETECTION_BACKEND", "cpp" if kind == "cpp" else "python")
    monkeypatch.setenv("ASTRO_BACKGROUND_THREADS", "1")
    monkeypatch.setenv("ASTRO_DETECTION_THREADS", "1")
    if kind == "cpp":
        native = pytest.importorskip("astro_pipeline._background_native")
        assert native.API_VERSION == 3
    if kind == "gpu":
        cp = pytest.importorskip("cupy")
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip("CUDA device required")
    return kind


def parameters(engine, improved=True):
    return DetectionParams(kernel_sigma=1 if improved else 2,
                           threshold_sigma=2 if improved else 3,
                           refine_blends=improved, pipeline_backend="gpu" if engine == "gpu" else "staged")


def match(sources, truth):
    if not sources:
        return [], [], []
    measured = np.array([[s.x_centroid, s.y_centroid] for s in sources])
    expected = np.array([[s["x"], s["y"]] for s in truth])
    distance = np.linalg.norm(measured[:, None]-expected[None], axis=2)
    ii, jj = linear_sum_assignment(np.where(distance <= 3, distance, 1e6))
    pairs = [(i, j) for i, j in zip(ii, jj) if distance[i, j] <= 3]
    errors = [float(distance[i, j]) for i, j in pairs]
    flux = [abs(sources[i].flux-truth[j]["flux"])/truth[j]["flux"] for i, j in pairs]
    return pairs, errors, flux


def test_medium_sources_all_recovered_without_unmatched_detections(engine):
    missed = {"medium_000": [9], "medium_001": [24], "medium_002": [9],
              "medium_003": [13, 23], "medium_004": [23], "medium_005": [17],
              "medium_007": [23, 24], "medium_008": [6, 8, 24]}
    errors, flux = [], []
    paths = sorted((ROOT/"gen_fits/medium").glob("*.fits"))
    assert len(paths) == 10
    for path in paths:
        truth = json.loads(path.with_suffix(".truth.json").read_text())["truth"]
        sources = detection.process_image(io_fits.read_fits(path), parameters(engine), 1024)
        pairs, positions, brightness = match(sources, truth)
        assert len(sources) == len(pairs) == len(truth) == 25
        for (i, j), error in zip(pairs, positions):
            if j in missed.get(path.stem, []):
                assert error < .5
            s = sources[i]
            assert s.area_pix >= 5 and s.xmin <= s.x_centroid <= s.xmax and s.ymin <= s.y_centroid <= s.ymax
        errors.extend(positions); flux.extend(brightness)
    assert np.median(errors) < .1 and np.quantile(errors, .95) < .3
    assert np.median(flux) < .1


def test_fresh_scenes_improve_completeness_without_added_false_detections(engine):
    totals = [dict(matched=0, extra=0, position=[], flux=[]) for _ in range(2)]
    for seed in range(1000000, 1000100):
        data, truth = synthetic.make_synthetic_image((256, 256), 25, seed)
        for k in range(2):
            sources = detection.process_image(ImageData(str(seed), data), parameters(engine, bool(k)), 1024)
            pairs, errors, flux = match(sources, truth)
            totals[k]["matched"] += len(pairs)
            totals[k]["extra"] += len(sources)-len(pairs)
            totals[k]["position"].extend(errors); totals[k]["flux"].extend(flux)
    baseline, improved = totals
    assert improved["matched"] > baseline["matched"]
    assert improved["matched"] >= 2450
    assert improved["extra"] == 0
    assert np.median(improved["position"]) < .1 and np.quantile(improved["position"], .95) < .3
    assert np.median(improved["flux"]) <= np.median(baseline["flux"])


@pytest.mark.parametrize("seed", [3, 31, 379])
def test_blank_sky_and_missing_observations_remain_blank(engine, seed):
    yy, xx = np.mgrid[:384, :384]
    valid = np.ones(xx.shape, bool); valid[:64, :128] = False; valid[80:100, 110:130] = False
    data = (100+.01*xx+.02*yy+np.random.default_rng(seed).normal(0, 2, xx.shape)).astype(np.float32)
    data[~valid] = 1e6
    assert detection.process_image(ImageData("blank", data, {}, valid), parameters(engine), 64) == []


@pytest.mark.parametrize("scene,expected", [("ellipse", 1), ("plateau", 1), ("unresolved", 1), ("resolved", 2)])
def test_single_sources_are_not_split_and_resolved_pairs_conserve_pixels(engine, scene, expected):
    yy, xx = np.mgrid[:64, :64]
    if scene == "ellipse":
        u = .8*(xx-31)+.6*(yy-31); v = -.6*(xx-31)+.8*(yy-31)
        data = 30*np.exp(-.5*(u*u/4+v*v))
    elif scene == "plateau":
        # The plateau must remain above the four-count threshold after smoothing.
        data = np.zeros(xx.shape); data[31, 25:37] = 20
    else:
        separation = 2 if scene == "unresolved" else 6
        data = 40*np.exp(-((xx-28)**2+(yy-31)**2)/4.5)+40*np.exp(-((xx-28-separation)**2+(yy-31)**2)/4.5)
    data = data.astype(np.float32)
    tile = Tile(scene, 0, 0, data, (0, 0, 64, 64), 4)
    sources = detection.detect(tile, 2., parameters(engine))
    assert len(sources) == expected
    from astro_pipeline.filtering import smooth
    selected = smooth(data, 1, "cpu") > 4
    assert sum(s.area_pix for s in sources) == np.count_nonzero(selected)
    assert sum(s.flux for s in sources) == pytest.approx(data[selected].sum(dtype=np.float64), rel=1e-12)


def test_refined_fits_are_isolated_between_concurrent_calls(engine):
    images = [io_fits.read_fits(ROOT/"gen_fits/medium"/f"medium_{i:03}.fits") for i in [1, 3, 8]]
    def process(image):
        return detection.process_image(image, parameters(engine), 64)
    expected = [process(image) for image in images]
    with ThreadPoolExecutor(max_workers=2) as pool:
        actual = list(pool.map(process, images))
    assert actual == expected


@pytest.mark.parametrize("index,missed", [(1, 24), (3, 13), (8, 8)])
def test_fitted_blend_measurements_match_on_identical_observations(engine, monkeypatch, index, missed):
    image = io_fits.read_fits(ROOT/"gen_fits/medium"/f"medium_{index:03}.fits")
    monkeypatch.setenv("ASTRO_BACKGROUND_BACKEND", "numpy")
    level, noise = background.estimate_background(image.data)
    residual = (image.data-level).astype(np.float32)
    tile = Tile(image.image_id, 0, 0, residual, (0, 0, *residual.shape), 4)
    monkeypatch.setenv("ASTRO_DETECTION_BACKEND", "python")
    expected = detection.detect(tile, noise, parameters("python"))
    monkeypatch.setenv("ASTRO_DETECTION_BACKEND", "cpp" if engine == "cpp" else "python")
    truth = json.loads((ROOT/"gen_fits/medium"/f"medium_{index:03}.truth.json").read_text())["truth"]
    for threads in ((1, 2, 4) if engine == "cpp" else (1,)):
        monkeypatch.setenv("ASTRO_DETECTION_THREADS", str(threads))
        actual = detection.detect(tile, noise, parameters(engine))
        pairs, errors, _ = match(actual, truth)
        assert len(actual) == len(pairs) == 25
        by_truth = {j: s for (i, j) in pairs for s in [actual[i]]}
        expected_pairs, _, _ = match(expected, truth)
        expected_by_truth = {j: expected[i] for i, j in expected_pairs}
        for j in (missed, min((j for j in range(25) if j != missed),
                             key=lambda j: (truth[j]["x"]-truth[missed]["x"])**2+
                                           (truth[j]["y"]-truth[missed]["y"])**2)):
            a, b = by_truth[j], expected_by_truth[j]
            assert (a.xmin, a.ymin, a.xmax, a.ymax, a.area_pix) == (b.xmin, b.ymin, b.xmax, b.ymax, b.area_pix)
            assert a.x_centroid == pytest.approx(b.x_centroid, abs=1e-4)
            assert a.y_centroid == pytest.approx(b.y_centroid, abs=1e-4)
            assert a.flux == pytest.approx(b.flux, rel=1e-5)
        # Every selected parent pixel is retained once, including modeled pairs.
        selected = filtering.smooth(residual, 1, "cpu") > 2*noise
        from scipy.ndimage import label
        labels, _ = label(selected, structure=np.ones((3, 3)))
        sizes = np.bincount(labels.ravel()); sizes[0] = 0
        retained = sizes[labels] >= 5
        assert sum(s.area_pix for s in actual) == np.count_nonzero(retained)
        assert sum(s.flux for s in actual) == pytest.approx(residual[retained].sum(dtype=np.float64), rel=1e-10)


def test_refined_catalogs_are_independent_of_tiles_and_process_workers(engine):
    from astro_pipeline.parallel import run_batch
    paths = [str(ROOT/"gen_fits/medium"/f"medium_{i:03}.fits") for i in (1, 3, 8)]
    params = parameters(engine)
    baseline = run_batch(paths, params, 1, None)
    for tile_size in (32, 64):
        tiled = run_batch(paths, params, 1, tile_size)
        for image_id in baseline:
            a = sorted(baseline[image_id], key=lambda s: (s.y_centroid, s.x_centroid))
            b = sorted(tiled[image_id], key=lambda s: (s.y_centroid, s.x_centroid))
            assert len(a) == len(b) == 25
            for left, right in zip(a, b):
                assert (left.xmin, left.ymin, left.xmax, left.ymax, left.area_pix) == (right.xmin, right.ymin, right.xmax, right.ymax, right.area_pix)
                assert left.x_centroid == pytest.approx(right.x_centroid, abs=1e-4)
                assert left.y_centroid == pytest.approx(right.y_centroid, abs=1e-4)
                assert left.flux == pytest.approx(right.flux, rel=1e-5)
    if engine != "gpu":
        for workers in (2, 4):
            assert run_batch(paths, params, workers, None) == baseline
    else:
        assert run_batch(paths, params, 1, None, prefetch=1) == baseline
