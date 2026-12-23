"""Unit tests that need no model files and no particular hardware."""

from __future__ import annotations

import numpy as np
import pytest

from facefx import hardware
from facefx.backends import BACKENDS, BackendUnsupported, TensorInfo, create_session, make_feeds, resolve_shape
from facefx.bench import pipeline, report, select
from facefx.bench.stats import summarize
from facefx.bench.sysmon import SystemMonitor
from facefx.models import download
from facefx.models.catalog import CATALOG, ROLES, ModelEntry

TARGET = {
    "cpu_match": "i7-11700", "physical_cores": 8, "logical_processors": 16,
    "gpu_match": "UHD Graphics 750", "ram_gb": 32,
}


def _laptop() -> dict:
    return {
        "cpu": {"name": "11th Gen Intel(R) Core(TM) i7-11700 @ 2.50GHz", "physical_cores": 8, "logical_processors": 16},
        "memory": {"total_gb": 31.8},
        "display_adapters": [{"name": "Intel(R) UHD Graphics 750"}],
        "openvino": {"devices": {"CPU": {}, "GPU": {}}},
        "onnxruntime": {"providers": ["DmlExecutionProvider", "CPUExecutionProvider"]},
    }


# ------------------------------------------------------------------ hardware
def test_target_laptop_is_recognised():
    assert hardware.compare_to_target(_laptop(), TARGET) == {"is_target": True, "mismatches": []}


def test_other_machine_is_not_the_target():
    machine = _laptop()
    machine["cpu"] = {"name": "Intel(R) Xeon(R) Gold 6230R", "physical_cores": 2, "logical_processors": 2}
    machine["display_adapters"] = []
    check = hardware.compare_to_target(machine, TARGET)
    assert check["is_target"] is False
    assert len(check["mismatches"]) == 4


def test_available_backends_follow_the_runtimes():
    assert hardware.available_backends(_laptop()) == ["ov-cpu", "ov-gpu", "ov-gpu-f32", "ort-cpu", "ort-dml"]
    cpu_only = _laptop()
    cpu_only["openvino"]["devices"] = {"CPU": {}}
    cpu_only["onnxruntime"]["providers"] = ["CPUExecutionProvider"]
    assert hardware.available_backends(cpu_only) == ["ov-cpu", "ort-cpu"]


def test_snapshot_runs_on_this_machine():
    machine = hardware.snapshot()
    assert machine["cpu"]["logical_processors"] >= 1
    assert "is_target" in machine["target_check"]
    assert all(name in BACKENDS for name in machine["backends"])
    assert "Target" in hardware.format_summary(machine)


# ------------------------------------------------------------------ catalog
def test_catalog_entries_are_complete():
    for key, entry in CATALOG.items():
        assert entry.key == key
        assert entry.role in ROLES
        assert entry.url.startswith("https://")
        assert entry.size_bytes > 0
        assert len(entry.sha256) == 64
        assert entry.license_status in {"permissive", "restricted", "unclear"}
        assert entry.license_checked in {"upstream-file", "upstream-statement", "unverified"}
        assert all(dependency in CATALOG for dependency in entry.requires_per_frame)


def test_restricted_models_need_explicit_acceptance(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FACEFX_HOME", str(tmp_path))
    called = []
    monkeypatch.setattr(download, "ensure", lambda entry, **kwargs: called.append(entry.key))
    assert download.main(["--models", "inswapper_128,yunet"]) == 0
    assert called == ["yunet"]
    assert "inswapper_128" in capsys.readouterr().out


def test_verify_rejects_a_wrong_file(tmp_path):
    entry = ModelEntry("x", "detector", "x.onnx", "https://example.invalid/x", 4, "MIT", "permissive",
                       "unverified", "test", sha256="0" * 64)
    path = tmp_path / "x.onnx"
    path.write_bytes(b"abc")
    with pytest.raises(ValueError, match="size"):
        download.verify(entry, path)
    path.write_bytes(b"abcd")
    with pytest.raises(ValueError, match="SHA-256"):
        download.verify(entry, path)


# ------------------------------------------------------------------ backends
def test_resolve_shape_fills_dynamic_dimensions():
    assert resolve_shape([None, 3, None, None], (320, 240)) == (1, 3, 320, 240)
    assert resolve_shape([1, 3, 128, 128], (320, 320)) == (1, 3, 128, 128)
    assert resolve_shape([None, 512], (320, 320)) == (1, 512)


def test_feeds_are_deterministic_and_typed():
    inputs = [TensorInfo("target", (1, 3, 8, 8), np.dtype(np.float16)), TensorInfo("source", (1, 512), np.dtype(np.float32))]
    first, second = make_feeds(inputs, seed=3), make_feeds(inputs, seed=3)
    assert first["target"].dtype == np.float16 and first["source"].dtype == np.float32
    assert all(np.array_equal(first[name], second[name]) for name in first)
    assert not np.array_equal(first["source"], make_feeds(inputs, seed=4)["source"])


def test_create_session_reports_bad_requests(tmp_path):
    with pytest.raises(FileNotFoundError):
        create_session(tmp_path / "missing.onnx", "ov-cpu")
    present = tmp_path / "model.tflite"
    present.write_bytes(b"x")
    with pytest.raises(BackendUnsupported):
        create_session(present, "no-such-backend")
    with pytest.raises(BackendUnsupported):
        create_session(present, "ort-cpu")


# ------------------------------------------------------------------ statistics and monitor
def test_summarize():
    stats = summarize([10.0] * 95 + [50.0] * 5)
    assert stats["iterations"] == 100
    assert stats["median_ms"] == 10.0
    assert stats["mean_ms"] == 12.0
    assert stats["max_ms"] == 50.0
    assert stats["fps"] == pytest.approx(83.33)
    with pytest.raises(ValueError):
        summarize([])


def test_system_monitor_always_returns_a_sample():
    monitor = SystemMonitor(interval_s=0.05)
    monitor.start()
    usage = monitor.stop()
    assert usage["samples"] >= 1
    assert usage["rss_peak_mb"] > 0
    assert 0 <= usage["cpu_system_percent"] <= 100


# ------------------------------------------------------------------ selection
def _result(model: str, backend: str, median: float, p95: float | None = None, ok: bool = True) -> dict:
    return {"ok": ok, "model": model, "backend": backend, "median_ms": median,
            "p95_ms": p95 if p95 is not None else median * 1.2, "mean_ms": median}


def test_best_backend_is_lowest_p95_not_assumed_gpu():
    results = [_result("yunet", "ov-gpu", 6.0), _result("yunet", "ov-cpu", 3.0), _result("yunet", "ort-dml", 1.0, ok=False)]
    assert select.best_backends(results)["yunet"]["backend"] == "ov-cpu"


def test_highest_quality_model_within_budget_is_chosen():
    results = [
        _result("yunet", "ov-cpu", 3.0),
        _result("ghost_1_256", "ov-cpu", 20.0),       # fits, lower quality prior
        _result("hyperswap_1a_256", "ov-cpu", 35.0),  # fits (3 + 35 + 6 = 44 ms), highest prior
        _result("inswapper_128", "ov-cpu", 400.0),    # does not fit
    ]
    selection = select.choose(results, fps_target=20.0)
    assert selection["meets_target"] is True
    assert selection["face_model"]["model"] == "hyperswap_1a_256"
    assert selection["detector"]["model"] == "yunet"
    assert [row["fits_budget"] for row in selection["candidates"]] == [True, True, False]


def test_target_is_never_claimed_when_nothing_fits():
    results = [_result("yunet", "ov-cpu", 3.0), _result("ghost_1_256", "ov-cpu", 90.0),
               _result("inswapper_128", "ov-cpu", 500.0)]
    selection = select.choose(results, fps_target=20.0)
    assert selection["meets_target"] is False
    assert selection["face_model"]["model"] == "ghost_1_256"
    assert "No face model fits" in selection["reasons"][0]


def test_animator_cost_includes_its_per_frame_dependency():
    results = [_result("yunet", "ov-cpu", 3.0), _result("live_portrait_generator", "ov-cpu", 300.0),
               _result("live_portrait_motion_extractor", "ov-cpu", 40.0)]
    rows = select.choose(results)["candidates"]
    assert [row["model"] for row in rows] == ["live_portrait_generator"]
    assert rows[0]["model_ms"] == 340.0


def test_no_detector_means_no_selection():
    selection = select.choose([_result("ghost_1_256", "ov-cpu", 20.0)])
    assert selection["face_model"] is None and selection["meets_target"] is False


# ------------------------------------------------------------------ pipeline helpers and report
def test_synthetic_frame_is_repeatable():
    first, second = pipeline.synthetic_frame(320, 180, 0), pipeline.synthetic_frame(320, 180, 0)
    assert first.shape == (180, 320, 3) and first.dtype == np.uint8
    assert np.array_equal(first, second)


def test_face_transform_maps_the_face_box_onto_the_crop():
    matrix, (left, top, width, height) = pipeline.face_transform(1280, 720, 128)
    corner = matrix @ np.array([left + width, top + height, 1.0])
    assert corner == pytest.approx([128.0, 128.0], abs=0.5)
    mask = pipeline.soft_mask(128)
    assert mask.shape == (128, 128) and mask[0, 0] < 0.05 and mask[64, 64] > 0.95


def test_report_flags_non_target_machines_and_busy_cpus():
    machine = _laptop()
    machine["cpu"].update(avx2=True, avx512f=True)
    machine["memory"]["available_gb"] = 13.7
    machine["display_adapters"][0]["driver_version"] = "1"
    machine["target_check"] = {"is_target": False, "mismatches": ["CPU differs"]}
    results = [_result("yunet", "ov-cpu", 3.0), _result("ghost_1_256", "ov-cpu", 20.0),
               {"ok": False, "model": "ghost_1_256", "backend": "ort-dml", "error": "boom"}]
    for result in results[:2]:
        result.update(fps=10.0, cpu_process_percent=50.0, gpu_process_percent=None, rss_peak_mb=100.0,
                      gpu_process_memory_mb=None, load_ms=10.0, iterations=5)
    data = {
        "generated": "2026-12-21T00:00:00", "hardware": machine, "background_cpu_percent": 60.0,
        "settings": {"iters": 5, "warmup": 1, "max_seconds": 1.0, "seed": 0},
        "complexity": {"yunet": {"parameters_m": 0.05, "gmacs": 0.34}},
        "results": results, "pipelines": [], "selection": select.choose(results),
    }
    text = report.render(data)
    assert "NON-TARGET" in text and "CPU differs" in text
    assert "Warning" in text and "60 %" in text
    assert "boom" in text and "n/a" in text
    machine["target_check"] = {"is_target": True, "mismatches": []}
    assert "Machine: TARGET" in report.render(data)
