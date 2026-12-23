"""Tests that load real model files. Skipped when the files are not in models/."""

from __future__ import annotations

import numpy as np
import pytest

from facefx import hardware
from facefx.backends import create_session, make_feeds
from facefx.bench import worker
from facefx.models import complexity
from facefx.models.catalog import CATALOG
from facefx.models.download import is_present, local_path

pytestmark = pytest.mark.models
BACKENDS_HERE = hardware.available_backends(hardware.detect())


def _need(key: str):
    entry = CATALOG[key]
    if not is_present(entry):
        pytest.skip(f"{entry.model_filename} is not downloaded")
    return entry


@pytest.mark.parametrize("backend", ["ov-cpu", "ort-cpu"])
def test_detector_runs_and_backends_agree(backend):
    if backend not in BACKENDS_HERE:
        pytest.skip(f"{backend} not available here")
    entry = _need("yunet")
    session = create_session(local_path(entry), backend, dynamic_hw=entry.dynamic_hw)
    assert session.inputs[0].shape == (1, 3, 640, 640)
    outputs = session.run(make_feeds(session.inputs, seed=0))
    assert len(outputs) == 12

    reference = create_session(local_path(entry), "ort-cpu" if backend == "ov-cpu" else "ov-cpu",
                               dynamic_hw=entry.dynamic_hw)
    expected = reference.run(make_feeds(reference.inputs, seed=0))
    # Same seeded input on both runtimes must give the same numbers.
    assert np.allclose(np.asarray(outputs[0]), np.asarray(expected[0]), atol=1e-3)


def test_tflite_landmark_model_loads_in_openvino():
    entry = _need("mp_face_landmarks")
    session = create_session(local_path(entry), "ov-cpu", dynamic_hw=entry.dynamic_hw)
    outputs = session.run(make_feeds(session.inputs, seed=0))
    assert any(np.asarray(output).size == 478 * 3 for output in outputs)


def test_worker_produces_a_full_measurement():
    entry = _need("yunet")
    result = worker.run(str(local_path(entry)), "ov-cpu", dynamic_hw=entry.dynamic_hw, warmup=2,
                        iterations=12, max_seconds=5.0, seed=0, threads=0)
    assert result["ok"], result.get("error")
    assert result["iterations"] == 12
    assert 0 < result["min_ms"] <= result["median_ms"] <= result["p95_ms"] <= result["max_ms"]
    assert result["rss_peak_mb"] > 0 and result["cpu_process_percent"] is not None


def test_worker_reports_missing_backend_instead_of_crashing():
    entry = _need("yunet")
    if "ov-gpu" in BACKENDS_HERE:
        pytest.skip("this machine has an OpenVINO GPU device")
    result = worker.run(str(local_path(entry)), "ov-gpu", dynamic_hw=entry.dynamic_hw, warmup=1,
                        iterations=2, max_seconds=1.0, seed=0, threads=0)
    assert result["ok"] is False and result["error"]


def test_complexity_matches_known_reference():
    entry = _need("arcface_w600k_r50")
    measured = complexity.measure(local_path(entry), entry.dynamic_hw)
    # ArcFace R50 at 112x112 is published as about 6.3 GFLOPs and 43.6 M parameters.
    assert measured["gmacs"] == pytest.approx(6.3, abs=0.2)
    assert measured["parameters_m"] == pytest.approx(43.6, abs=0.5)
    assert measured["uncounted_ops"] == 0
