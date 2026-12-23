"""Phase 2 benchmark runner.

    python -m facefx.bench                     # every downloaded model, every available backend
    python -m facefx.bench --quick             # shorter runs, for a first look
    python -m facefx.bench --camera 0          # also time the pipeline on real webcam frames
    python -m facefx.bench --models yunet,ghost_1_256 --backends ov-cpu,ov-gpu

Writes reports/benchmark_report.md, reports/benchmark_latest.json and
config/selected_backend.json.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
from typing import Any

import psutil

from .. import hardware, paths
from ..backends import BACKENDS
from ..models import complexity
from ..models.catalog import CATALOG, ModelEntry
from ..models.download import is_present, local_path
from . import report, select
from .worker import RESULT_MARKER

PIPELINE_CANDIDATES = 3


def _spawn(module: str, arguments: list[str], timeout_s: float) -> dict[str, Any]:
    """Run a worker module in a fresh interpreter and parse its result line."""
    environment = dict(os.environ)
    source = str(paths.project_root() / "src")
    environment["PYTHONPATH"] = source + os.pathsep + environment.get("PYTHONPATH", "")
    try:
        done = subprocess.run(
            [sys.executable, "-m", module, *arguments],
            capture_output=True, text=True, timeout=timeout_s, env=environment,
            cwd=str(paths.project_root()), check=False,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"timed out after {timeout_s:.0f} s", "unsupported": False}
    for line in reversed(done.stdout.splitlines()):
        if line.startswith(RESULT_MARKER):
            return json.loads(line[len(RESULT_MARKER):])
    tail = (done.stderr or done.stdout).strip().splitlines()[-3:]
    return {
        "ok": False,
        "error": f"worker exited with code {done.returncode}: {' | '.join(tail)}"[:600],
        "unsupported": False,
    }


def _hw(entry: ModelEntry) -> str:
    return f"{entry.dynamic_hw[0]}x{entry.dynamic_hw[1]}"


def bench_model(entry: ModelEntry, backend: str, args: argparse.Namespace) -> dict[str, Any]:
    path = local_path(entry)
    if BACKENDS[backend].runtime == "onnxruntime" and path.suffix.lower() != ".onnx":
        result: dict[str, Any] = {"ok": False, "unsupported": True,
                                  "error": f"ONNX Runtime cannot load {path.suffix} files"}
    else:
        result = _spawn(
            "facefx.bench.worker",
            ["--model-path", str(path), "--backend", backend, "--dynamic-hw", _hw(entry),
             "--warmup", str(args.warmup), "--iters", str(args.iters),
             "--max-seconds", str(args.max_seconds), "--seed", str(args.seed), "--threads", str(args.threads)],
            args.timeout,
        )
    result.update(model=entry.key, role=entry.role, backend=backend)
    return result


def bench_pipeline(
    detector: dict[str, Any], face: dict[str, Any], args: argparse.Namespace, camera: int
) -> dict[str, Any]:
    detector_entry, face_entry = CATALOG[detector["model"]], CATALOG[face["model"]]
    result = _spawn(
        "facefx.bench.pipeline",
        ["--detector-path", str(local_path(detector_entry)), "--detector-backend", detector["backend"],
         "--detector-hw", _hw(detector_entry),
         "--swap-path", str(local_path(face_entry)), "--swap-backend", face["backend"],
         "--swap-hw", _hw(face_entry), "--frame", args.frame, "--camera", str(camera),
         "--warmup", str(min(args.warmup, 10)), "--iters", str(args.iters),
         "--max-seconds", str(args.max_seconds), "--seed", str(args.seed), "--threads", str(args.threads)],
        args.timeout,
    )
    result.update(detector_model=detector["model"], swap_model=face["model"])
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark models and backends; select the best.")
    parser.add_argument("--models", default="", help="comma-separated catalog keys (default: all downloaded)")
    parser.add_argument("--backends", default="", help="comma-separated backend ids (default: all available)")
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--max-seconds", type=float, default=20.0, help="time limit of one timed loop")
    parser.add_argument("--quick", action="store_true", help="60 runs / 6 s per measurement")
    parser.add_argument("--timeout", type=float, default=600.0, help="hard limit for one worker process")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=0, help="CPU threads; 0 = runtime default")
    parser.add_argument("--fps-target", type=float, default=20.0)
    parser.add_argument("--frame", default="720x1280", help="HEIGHTxWIDTH of the pipeline test frame")
    parser.add_argument("--camera", type=int, default=-1, help="webcam index for a real-frame pipeline run")
    parser.add_argument("--skip-pipeline", action="store_true")
    args = parser.parse_args(argv)
    if args.quick:
        args.iters, args.max_seconds = min(args.iters, 60), min(args.max_seconds, 6.0)

    machine = hardware.snapshot()
    print(hardware.format_summary(machine), flush=True)
    background = psutil.cpu_percent(interval=2.0)
    print(f"Background CPU load: {background:.0f} %", flush=True)

    backends = machine["backends"]
    if args.backends:
        wanted = [name.strip() for name in args.backends.split(",") if name.strip()]
        unknown = [name for name in wanted if name not in BACKENDS]
        if unknown:
            print(f"Unknown backends: {unknown}. Known: {list(BACKENDS)}", file=sys.stderr)
            return 2
        backends = [name for name in wanted if name in backends]
    if not backends:
        print("No inference backend is available on this machine.", file=sys.stderr)
        return 1

    keys = [key.strip() for key in args.models.split(",") if key.strip()] or list(CATALOG)
    unknown = [key for key in keys if key not in CATALOG]
    if unknown:
        print(f"Unknown models: {unknown}. Known: {list(CATALOG)}", file=sys.stderr)
        return 2
    entries = [CATALOG[key] for key in keys if is_present(CATALOG[key])]
    missing = [key for key in keys if not is_present(CATALOG[key])]
    if missing:
        print(f"Not downloaded, skipped: {', '.join(missing)}", flush=True)
    if not entries:
        print("No models found in models/. Run: python -m facefx.models.download", file=sys.stderr)
        return 1

    print("\nMeasuring model complexity ...", flush=True)
    model_complexity = complexity.measure_catalog([entry.key for entry in entries])

    results: list[dict[str, Any]] = []
    total = len(entries) * len(backends)
    for entry in entries:
        for backend in backends:
            print(f"[{len(results) + 1}/{total}] {entry.key} on {backend} ... ", end="", flush=True)
            result = bench_model(entry, backend, args)
            results.append(result)
            if result.get("ok"):
                print(f"median {result['median_ms']:.2f} ms, p95 {result['p95_ms']:.2f} ms", flush=True)
            else:
                print(f"not run ({str(result.get('error'))[:90]})", flush=True)
            time.sleep(1.0)  # let the machine settle between measurements

    selection = select.choose(results, fps_target=args.fps_target)

    pipelines: list[dict[str, Any]] = []
    detector, chosen = selection["detector"], selection["face_model"]
    if not args.skip_pipeline and detector and chosen:
        swappers = [row for row in selection["candidates"] if CATALOG[row["model"]].role == "swapper"]
        ordered = [row for row in swappers if row["model"] == chosen["model"]]
        ordered += [row for row in swappers if row["model"] != chosen["model"]]
        for index, row in enumerate(ordered[:PIPELINE_CANDIDATES]):
            print(f"Pipeline: {detector['model']} + {row['model']} ... ", end="", flush=True)
            run = bench_pipeline(detector, row, args, -1)
            pipelines.append(run)
            print(f"{run['total']['mean_ms']:.1f} ms per frame" if run.get("ok") else f"failed ({run.get('error')})",
                  flush=True)
            if index == 0 and args.camera >= 0:
                print(f"Pipeline on camera {args.camera} ... ", end="", flush=True)
                run = bench_pipeline(detector, row, args, args.camera)
                pipelines.append(run)
                print("done" if run.get("ok") else f"failed ({run.get('error')})", flush=True)
        measured_run = next((run for run in pipelines if run.get("ok") and run["swap_model"] == chosen["model"]
                             and "camera" not in run), None)
        if measured_run:
            selection["measured_frame_ms"] = measured_run["total"]["mean_ms"]
            selection["measured_fps"] = measured_run["total"]["fps"]
            selection["meets_target"] = measured_run["total"]["p95_ms"] <= selection["budget_ms"]
            selection["reasons"].append(
                f"Measured pipeline for '{chosen['model']}': mean {measured_run['total']['mean_ms']:.1f} ms, "
                f"P95 {measured_run['total']['p95_ms']:.1f} ms per frame = "
                f"{measured_run['total']['fps']:.1f} FPS of processing. The target counts as met only when "
                f"P95 is within the {selection['budget_ms']:.0f} ms budget."
            )

    now = dt.datetime.now().astimezone()
    data = {
        "generated": now.isoformat(timespec="seconds"),
        "hardware": machine,
        "background_cpu_percent": background,
        "settings": {"iters": args.iters, "warmup": args.warmup, "max_seconds": args.max_seconds,
                     "seed": args.seed, "threads": args.threads, "frame": args.frame},
        "complexity": model_complexity,
        "results": results,
        "pipelines": pipelines,
        "selection": selection,
    }

    reports = paths.reports_dir()
    reports.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, indent=2, default=str)
    (reports / f"benchmark-{now:%Y%m%d-%H%M%S}.json").write_text(payload, encoding="utf-8")
    (reports / "benchmark_latest.json").write_text(payload, encoding="utf-8")
    (reports / "benchmark_report.md").write_text(report.render(data), encoding="utf-8")

    selected = {
        "generated": data["generated"],
        "is_target": machine["target_check"]["is_target"],
        "valid_for_application": machine["target_check"]["is_target"] and selection["face_model"] is not None,
        "selection": selection,
    }
    config = paths.config_dir()
    config.mkdir(parents=True, exist_ok=True)
    (config / "selected_backend.json").write_text(json.dumps(selected, indent=2, default=str), encoding="utf-8")

    print(f"\nReport: {reports / 'benchmark_report.md'}")
    print("\n".join(selection["reasons"]))
    if not machine["target_check"]["is_target"]:
        print("NOTE: this is not the target machine; the selection is not valid for the laptop.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
