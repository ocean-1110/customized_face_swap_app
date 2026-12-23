"""Phase 1: hardware and runtime detection.

Detects the machine this code is running on and compares it with the target
described in ``config/target_hardware.toml``. The project is developed on one
computer and used on another, so nothing here is assumed: every benchmark
result carries the ``is_target`` flag computed by :func:`compare_to_target`.

Run:  python -m facefx.hardware
"""

from __future__ import annotations

import argparse
import ctypes
import json
import platform
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import psutil

from . import paths

# IsProcessorFeaturePresent constants (winnt.h)
_PF_AVX2 = 40
_PF_AVX512F = 41


def _cpu_name() -> str:
    if sys.platform == "win32":
        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            try:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
            finally:
                winreg.CloseKey(key)
        except OSError:
            pass
    return platform.processor() or "unknown"


def _cpu_feature(code: int) -> bool | None:
    if sys.platform != "win32":
        return None
    try:
        return bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(code))
    except (AttributeError, OSError):
        return None


def _display_adapters() -> list[dict[str, Any]]:
    """Display adapters from WMI. Empty list when the query is unavailable."""
    if sys.platform != "win32":
        return []
    command = (
        "Get-CimInstance Win32_VideoController | "
        "Select-Object Name,DriverVersion,AdapterCompatibility | ConvertTo-Json -Compress"
    )
    try:
        done = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", command],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        data = json.loads(done.stdout) if done.stdout.strip() else []
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError):
        return []
    if isinstance(data, dict):
        data = [data]
    return [
        {
            "name": str(item.get("Name") or ""),
            "driver_version": str(item.get("DriverVersion") or ""),
            "vendor": str(item.get("AdapterCompatibility") or ""),
        }
        for item in data
    ]


def _openvino_info() -> dict[str, Any]:
    try:
        import openvino as ov
    except Exception as exc:  # import can fail on a missing VC++ runtime
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}
    info: dict[str, Any] = {"available": True, "version": ov.get_version(), "devices": {}}
    try:
        core = ov.Core()
        for device in core.available_devices:
            entry: dict[str, Any] = {}
            for prop in ("FULL_DEVICE_NAME", "OPTIMIZATION_CAPABILITIES"):
                try:
                    entry[prop.lower()] = core.get_property(device, prop)
                except Exception:
                    pass
            info["devices"][device] = entry
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def _onnxruntime_info() -> dict[str, Any]:
    try:
        import onnxruntime as ort
    except Exception as exc:
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}
    return {
        "available": True,
        "version": ort.__version__,
        "providers": list(ort.get_available_providers()),
    }


def detect() -> dict[str, Any]:
    """Describe the machine this process runs on."""
    memory = psutil.virtual_memory()
    return {
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "edition": platform.win32_edition() if sys.platform == "win32" else "",
        },
        "python": platform.python_version(),
        "cpu": {
            "name": _cpu_name(),
            "physical_cores": psutil.cpu_count(logical=False),
            "logical_processors": psutil.cpu_count(logical=True),
            "avx2": _cpu_feature(_PF_AVX2),
            "avx512f": _cpu_feature(_PF_AVX512F),
        },
        "memory": {
            "total_gb": round(memory.total / 2**30, 1),
            "available_gb": round(memory.available / 2**30, 1),
        },
        "display_adapters": _display_adapters(),
        "openvino": _openvino_info(),
        "onnxruntime": _onnxruntime_info(),
    }


def load_target(path: Path | None = None) -> dict[str, Any]:
    path = path or (paths.config_dir() / "target_hardware.toml")
    with open(path, "rb") as handle:
        return tomllib.load(handle).get("target", {})


def compare_to_target(hardware: dict[str, Any], target: dict[str, Any]) -> dict[str, Any]:
    """Return ``{"is_target": bool, "mismatches": [...]}`` for this machine."""
    mismatches: list[str] = []
    cpu = hardware.get("cpu", {})

    cpu_match = str(target.get("cpu_match", "")).lower()
    if cpu_match and cpu_match not in str(cpu.get("name", "")).lower():
        mismatches.append(f"CPU is '{cpu.get('name')}', expected one containing '{target['cpu_match']}'")

    for key in ("physical_cores", "logical_processors"):
        if key in target and cpu.get(key) != target[key]:
            mismatches.append(f"{key} is {cpu.get(key)}, expected {target[key]}")

    gpu_match = str(target.get("gpu_match", "")).lower()
    if gpu_match:
        names = [str(a.get("name", "")) for a in hardware.get("display_adapters", [])]
        if not any(gpu_match in name.lower() for name in names):
            mismatches.append(
                f"no display adapter containing '{target['gpu_match']}' (found: {names or 'none'})"
            )

    if "ram_gb" in target:
        total = float(hardware.get("memory", {}).get("total_gb", 0))
        # Installed RAM is reported a little below its nominal size.
        if abs(total - float(target["ram_gb"])) > 0.1 * float(target["ram_gb"]):
            mismatches.append(f"RAM is {total} GB, expected about {target['ram_gb']} GB")

    return {"is_target": not mismatches, "mismatches": mismatches}


def available_backends(hardware: dict[str, Any]) -> list[str]:
    """Backend ids (see facefx.backends) that this machine's runtimes expose."""
    found: list[str] = []
    devices = hardware.get("openvino", {}).get("devices", {})
    if "CPU" in devices:
        found.append("ov-cpu")
    if any(name == "GPU" or name.startswith("GPU.") for name in devices):
        found += ["ov-gpu", "ov-gpu-f32"]
    providers = hardware.get("onnxruntime", {}).get("providers", [])
    if "CPUExecutionProvider" in providers:
        found.append("ort-cpu")
    if "DmlExecutionProvider" in providers:
        found.append("ort-dml")
    return found


def snapshot() -> dict[str, Any]:
    """Hardware description plus the target comparison."""
    hardware = detect()
    try:
        hardware["target_check"] = compare_to_target(hardware, load_target())
    except (OSError, tomllib.TOMLDecodeError) as exc:
        hardware["target_check"] = {
            "is_target": False,
            "mismatches": [f"target_hardware.toml unreadable: {exc}"],
        }
    hardware["backends"] = available_backends(hardware)
    return hardware


def format_summary(hardware: dict[str, Any]) -> str:
    cpu, memory = hardware["cpu"], hardware["memory"]
    lines = [
        f"OS       : {hardware['os']['system']} {hardware['os']['release']} ({hardware['os']['version']})",
        f"Python   : {hardware['python']}",
        f"CPU      : {cpu['name']} | {cpu['physical_cores']} cores / {cpu['logical_processors']} threads"
        f" | AVX2={cpu['avx2']} AVX-512F={cpu['avx512f']}",
        f"RAM      : {memory['total_gb']} GB total, {memory['available_gb']} GB available",
    ]
    for adapter in hardware["display_adapters"] or [{"name": "(none reported)", "driver_version": ""}]:
        lines.append(f"Display  : {adapter['name']} (driver {adapter['driver_version']})")
    openvino = hardware["openvino"]
    if openvino.get("available"):
        devices = ", ".join(
            f"{name} [{entry.get('full_device_name', '?')}]" for name, entry in openvino["devices"].items()
        )
        lines.append(f"OpenVINO : {openvino['version']} | devices: {devices or 'none'}")
    else:
        lines.append(f"OpenVINO : NOT AVAILABLE ({openvino.get('error')})")
    runtime = hardware["onnxruntime"]
    if runtime.get("available"):
        lines.append(f"ONNX RT  : {runtime['version']} | providers: {', '.join(runtime['providers'])}")
    else:
        lines.append(f"ONNX RT  : NOT AVAILABLE ({runtime.get('error')})")
    lines.append(f"Backends : {', '.join(hardware['backends']) or 'none'}")
    check = hardware["target_check"]
    if check["is_target"]:
        lines.append("Target   : YES - this machine matches config/target_hardware.toml")
    else:
        lines.append("Target   : NO - benchmarks from this machine are NOT valid for model selection")
        lines += [f"           - {item}" for item in check["mismatches"]]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Detect hardware and inference runtimes.")
    parser.add_argument("--json", action="store_true", help="print JSON instead of the summary")
    parser.add_argument("--no-save", action="store_true", help="do not write reports/hardware.json")
    args = parser.parse_args(argv)

    hardware = snapshot()
    if not args.no_save:
        out = paths.reports_dir() / "hardware.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(hardware, indent=2, default=str), encoding="utf-8")
    print(json.dumps(hardware, indent=2, default=str) if args.json else format_summary(hardware))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
