"""Render the benchmark data as a Markdown report."""

from __future__ import annotations

from typing import Any

from ..backends import BACKENDS
from ..models.catalog import CATALOG
from .pipeline import STAGES


def _value(value: Any, digits: int = 1) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines


def render(data: dict[str, Any]) -> str:
    hardware = data["hardware"]
    check = hardware["target_check"]
    settings = data["settings"]
    selection = data["selection"]
    out: list[str] = ["# Benchmark report", "", f"Generated: {data['generated']}", ""]

    if check["is_target"]:
        out += ["**Machine: TARGET.** This computer matches `config/target_hardware.toml`; "
                "the selection below is valid.", ""]
    else:
        out += [
            "> **Machine: NON-TARGET.** This computer does not match `config/target_hardware.toml`. "
            "The latency figures describe this machine only and must not be used to choose a model "
            "or backend for the laptop. Run `scripts\\benchmark.ps1` on the laptop.",
            "",
        ]
        out += [f"> - {item}" for item in check["mismatches"]] + [""]

    background = data.get("background_cpu_percent")
    if background is not None and background > 15:
        out += [
            f"> **Warning:** other programs were using {background:.0f} % of the CPU when the benchmark "
            "started. Latencies are inflated and noisy; close other programs and run again.",
            "",
        ]

    cpu = hardware["cpu"]
    out += ["## Machine", ""]
    out += [
        f"- CPU: {cpu['name']}, {cpu['physical_cores']} cores / {cpu['logical_processors']} threads, "
        f"AVX2={cpu['avx2']}, AVX-512F={cpu['avx512f']}",
        f"- RAM: {hardware['memory']['total_gb']} GB total, {hardware['memory']['available_gb']} GB available",
    ]
    for adapter in hardware["display_adapters"]:
        out.append(f"- Display adapter: {adapter['name']} (driver {adapter['driver_version']})")
    openvino, runtime = hardware["openvino"], hardware["onnxruntime"]
    out.append(f"- OpenVINO: {openvino.get('version', 'not available')}, devices: "
               f"{', '.join(openvino.get('devices', {})) or 'none'}")
    out.append(f"- ONNX Runtime: {runtime.get('version', 'not available')}, providers: "
               f"{', '.join(runtime.get('providers', [])) or 'none'}")
    out.append(f"- Background CPU load before the run: {_value(background)} %")
    out.append("")

    out += ["## Method", ""]
    out += [
        f"- One process per model and backend; batch size 1; one reused session; seed {settings['seed']}, "
        "so every backend receives identical input tensors.",
        f"- Up to {settings['warmup']} warm-up runs (not timed), then up to {settings['iters']} timed runs "
        f"or {settings['max_seconds']:.0f} s, whichever comes first (never fewer than 10).",
        "- CPU % is this process's share of all logical processors. GPU % and GPU memory come from the "
        "Windows GPU performance counters for this process; `n/a` means the counters do not exist here.",
        "- FPS in the model table is 1000 / mean latency of that model alone, not of the application.",
        "",
    ]

    complexity = data.get("complexity", {})
    out += ["## Model complexity (independent of the machine)", ""]
    rows = []
    for key, item in complexity.items():
        entry = CATALOG[key]
        rows.append([
            key, entry.role, _value(entry.size_bytes / 2**20), _value(item.get("parameters_m"), 2),
            _value(item.get("gmacs"), 2), "x".join(str(d) for d in entry.dynamic_hw), entry.license_status,
        ])
    out += _table(["Model", "Role", "File MB", "Params M", "GMACs", "Input", "Licence"], rows) + [""]

    out += ["## Inference latency per model and backend", ""]
    rows, failures = [], []
    for result in data["results"]:
        label = BACKENDS[result["backend"]].label
        if not result.get("ok"):
            failures.append(f"- `{result['model']}` on {label}: {result.get('error', 'unknown error')}".replace("\n", " "))
            continue
        rows.append([
            result["model"], label, _value(result["mean_ms"], 2), _value(result["median_ms"], 2),
            _value(result["p95_ms"], 2), _value(result["fps"]), _value(result["cpu_process_percent"]),
            _value(result["gpu_process_percent"]), _value(result["rss_peak_mb"], 0),
            _value(result["gpu_process_memory_mb"], 0), _value(result["load_ms"], 0), str(result["iterations"]),
        ])
    out += _table(
        ["Model", "Backend", "Mean ms", "Median ms", "P95 ms", "FPS", "CPU %", "GPU %", "RAM MB",
         "GPU mem MB", "Load ms", "Runs"],
        rows,
    ) + [""]
    if failures:
        out += ["Did not run:", ""] + failures + [""]

    out += ["## Best backend per model", ""]
    rows = [[key, BACKENDS[backend].label] for key, backend in selection["best_backend"].items()]
    out += _table(["Model", "Fastest backend (lowest P95)"], rows) + [""]

    pipelines = data.get("pipelines", [])
    out += ["## End-to-end pipeline latency", ""]
    if not pipelines:
        out += ["Not measured.", ""]
    for run in pipelines:
        title = f"### {run['detector_model']} + {run['swap_model']}"
        out += [title, ""]
        if not run.get("ok"):
            out += [f"Failed: {run.get('error')}", ""]
            continue
        source = "webcam" if "camera" in run else "synthetic frame"
        out.append(
            f"Frame {run['frame'][0]}x{run['frame'][1]} ({source}), face crop {run['crop']} px, detector on "
            f"{BACKENDS[run['detector']['backend']].label}, face model on {BACKENDS[run['swap']['backend']].label}."
        )
        out.append("")
        total = run["total"]
        rows = [[stage, _value(run["stages"][stage]["mean_ms"], 2), _value(run["stages"][stage]["p95_ms"], 2),
                 f"{100 * run['stages'][stage]['mean_ms'] / total['mean_ms']:.0f} %"] for stage in STAGES]
        rows.append(["**total**", f"**{total['mean_ms']:.2f}**", f"**{total['p95_ms']:.2f}**", "100 %"])
        out += _table(["Stage", "Mean ms", "P95 ms", "Share"], rows) + [""]
        out.append(
            f"Processing rate {total['fps']:.1f} FPS (median {total['median_ms']:.1f} ms). CPU "
            f"{_value(run['cpu_process_percent'])} %, GPU {_value(run['gpu_process_percent'])} %, RAM "
            f"{_value(run['rss_peak_mb'], 0)} MB, GPU memory {_value(run['gpu_process_memory_mb'], 0)} MB."
        )
        camera = run.get("camera")
        if camera and "delivered_fps" in camera:
            out.append(
                f"Camera {camera['index']} delivered {camera['width']}x{camera['height']} at "
                f"{camera['delivered_fps']:.1f} FPS; the application cannot be faster than the camera."
            )
        slowest = max(STAGES, key=lambda stage: run["stages"][stage]["mean_ms"])
        out += [f"Bottleneck: `{slowest}`.", ""]

    out += ["## Selection", ""]
    if not check["is_target"]:
        out += ["Shown for completeness only; **not valid for the laptop** (non-target machine).", ""]
    for slot, label in (("detector", "Face detector"), ("landmarks", "Landmarks (region mode)"),
                        ("verifier", "Participant verification")):
        item = selection.get(slot)
        if item:
            out.append(f"- {label}: `{item['model']}` on {BACKENDS[item['backend']].label} "
                       f"(median {item['median_ms']:.2f} ms)")
    face = selection.get("face_model")
    if face:
        out.append(
            f"- Face model: `{face['model']}` on {BACKENDS[face['backend']].label}, estimated "
            f"{face['estimated_frame_ms']:.1f} ms per frame = {face['estimated_fps']:.1f} FPS"
        )
    out.append(f"- Meets the {selection['fps_target']:.0f} FPS target: "
               f"{'yes' if selection['meets_target'] else 'NO'}")
    out.append("")
    for reason in selection["reasons"]:
        out += [reason, ""]

    if selection["candidates"]:
        rows = [[row["model"], BACKENDS[row["backend"]].label, _value(row["model_ms"], 1),
                 _value(row["estimated_frame_ms"], 1), _value(row["estimated_fps"]),
                 "yes" if row["fits_budget"] else "no", str(row["quality_prior"]), row["license_status"]]
                for row in selection["candidates"]]
        out += _table(["Face model", "Backend", "Model ms", "Est. frame ms", "Est. FPS", "Fits budget",
                       "Quality prior", "Licence"], rows)
        out += ["", "Quality prior is a provisional ranking from published model behaviour, not a "
                    "measurement of this project. It is confirmed by eye in Phase 4.", ""]
    return "\n".join(out)
