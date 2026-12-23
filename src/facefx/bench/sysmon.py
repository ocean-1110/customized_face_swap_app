"""CPU, memory and GPU sampling for a running benchmark.

GPU figures come from the Windows performance counters "GPU Engine" and
"GPU Process Memory" (the same source as Task Manager), read through PDH with
ctypes so no extra package is needed. English counter names are requested
explicitly, so this works on localised Windows too. When the counters do not
exist (no WDDM 2.x GPU, or not Windows) the GPU fields are ``None``; they are
never guessed.
"""

from __future__ import annotations

import ctypes
import os
import re
import sys
import threading
from ctypes import wintypes
from typing import Any

import psutil

_PDH_FMT_DOUBLE = 0x00000200
_PDH_MORE_DATA = 0x800007D2
_ENGINE_TYPE = re.compile(r"engtype_(\w+)", re.IGNORECASE)


class _CounterValue(ctypes.Structure):
    _fields_ = [("CStatus", wintypes.DWORD), ("doubleValue", ctypes.c_double)]


class _CounterItem(ctypes.Structure):
    _fields_ = [("szName", wintypes.LPWSTR), ("FmtValue", _CounterValue)]


class GpuCounters:
    """Wildcard GPU counters. ``available`` is False when they cannot be opened."""

    _PATHS = {
        "engine": r"\GPU Engine(*)\Utilization Percentage",
        "shared": r"\GPU Process Memory(*)\Shared Usage",
        "dedicated": r"\GPU Process Memory(*)\Dedicated Usage",
    }

    def __init__(self) -> None:
        self.available = False
        self._query = ctypes.c_void_p()
        self._counters: dict[str, ctypes.c_void_p] = {}
        if sys.platform != "win32":
            return
        try:
            self._pdh = ctypes.WinDLL("pdh")
        except OSError:
            return
        pdh = self._pdh
        pdh.PdhOpenQueryW.argtypes = [wintypes.LPCWSTR, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        pdh.PdhAddEnglishCounterW.argtypes = [
            ctypes.c_void_p, wintypes.LPCWSTR, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
        ]
        pdh.PdhCollectQueryData.argtypes = [ctypes.c_void_p]
        pdh.PdhGetFormattedCounterArrayW.argtypes = [
            ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
            ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p,
        ]
        pdh.PdhCloseQuery.argtypes = [ctypes.c_void_p]
        for function in (
            pdh.PdhOpenQueryW, pdh.PdhAddEnglishCounterW, pdh.PdhCollectQueryData,
            pdh.PdhGetFormattedCounterArrayW, pdh.PdhCloseQuery,
        ):
            function.restype = wintypes.DWORD

        if pdh.PdhOpenQueryW(None, None, ctypes.byref(self._query)) != 0:
            return
        for name, path in self._PATHS.items():
            handle = ctypes.c_void_p()
            if pdh.PdhAddEnglishCounterW(self._query, path, None, ctypes.byref(handle)) == 0:
                self._counters[name] = handle
        if "engine" not in self._counters:
            self.close()
            return
        pdh.PdhCollectQueryData(self._query)  # rate counters need a first sample
        self.available = True

    def _read(self, name: str) -> dict[str, float]:
        handle = self._counters.get(name)
        if handle is None:
            return {}
        size, count = wintypes.DWORD(0), wintypes.DWORD(0)
        status = self._pdh.PdhGetFormattedCounterArrayW(
            handle, _PDH_FMT_DOUBLE, ctypes.byref(size), ctypes.byref(count), None
        )
        if status != _PDH_MORE_DATA or size.value == 0:
            return {}
        buffer = ctypes.create_string_buffer(size.value)
        status = self._pdh.PdhGetFormattedCounterArrayW(
            handle, _PDH_FMT_DOUBLE, ctypes.byref(size), ctypes.byref(count), buffer
        )
        if status != 0:
            return {}
        items = ctypes.cast(buffer, ctypes.POINTER(_CounterItem))
        values: dict[str, float] = {}
        for index in range(count.value):
            item = items[index]
            if item.FmtValue.CStatus == 0 and item.szName:
                values[item.szName] = values.get(item.szName, 0.0) + float(item.FmtValue.doubleValue)
        return values

    def sample(self, pid: int) -> dict[str, float] | None:
        """One reading: GPU utilisation (process and whole system) and process GPU memory."""
        if not self.available:
            return None
        if self._pdh.PdhCollectQueryData(self._query) != 0:
            return None
        marker = f"pid_{pid}_"
        process_by_type: dict[str, float] = {}
        system_by_type: dict[str, float] = {}
        for instance, value in self._read("engine").items():
            match = _ENGINE_TYPE.search(instance)
            engine = match.group(1) if match else "unknown"
            system_by_type[engine] = system_by_type.get(engine, 0.0) + value
            if marker in instance:
                process_by_type[engine] = process_by_type.get(engine, 0.0) + value
        memory = 0.0
        for name in ("shared", "dedicated"):
            memory += sum(v for instance, v in self._read(name).items() if marker in instance)
        return {
            # The busiest engine type is what Task Manager shows as the GPU load.
            "process_percent": min(100.0, max(process_by_type.values(), default=0.0)),
            "system_percent": min(100.0, max(system_by_type.values(), default=0.0)),
            "process_memory_mb": memory / 2**20,
        }

    def close(self) -> None:
        if self._query:
            self._pdh.PdhCloseQuery(self._query)
            self._query = ctypes.c_void_p()
        self.available = False


class SystemMonitor:
    """Samples this process in a background thread between ``start`` and ``stop``."""

    def __init__(self, interval_s: float = 0.25) -> None:
        self._interval = interval_s
        self._process = psutil.Process(os.getpid())
        self._logical = psutil.cpu_count(logical=True) or 1
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._gpu: GpuCounters | None = None
        self._samples: dict[str, list[float]] = {}

    def start(self) -> None:
        self._samples = {key: [] for key in ("cpu_proc", "cpu_sys", "rss", "gpu_proc", "gpu_sys", "gpu_mem")}
        self._gpu = GpuCounters()
        self._process.cpu_percent(None)
        psutil.cpu_percent(None)
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="facefx-sysmon", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.wait(self._interval):
            self._take()

    def _take(self) -> None:
        samples = self._samples
        # Process CPU is reported per core by psutil; normalise to the whole machine.
        samples["cpu_proc"].append(self._process.cpu_percent(None) / self._logical)
        samples["cpu_sys"].append(psutil.cpu_percent(None))
        samples["rss"].append(self._process.memory_info().rss / 2**20)
        reading = self._gpu.sample(self._process.pid) if self._gpu else None
        if reading:
            samples["gpu_proc"].append(reading["process_percent"])
            samples["gpu_sys"].append(reading["system_percent"])
            samples["gpu_mem"].append(reading["process_memory_mb"])

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        self._take()  # guarantees at least one sample for very short runs
        if self._gpu:
            self._gpu.close()

        def mean(key: str) -> float | None:
            values = self._samples[key]
            return round(sum(values) / len(values), 1) if values else None

        def peak(key: str) -> float | None:
            values = self._samples[key]
            return round(max(values), 1) if values else None

        return {
            "cpu_process_percent": mean("cpu_proc"),
            "cpu_system_percent": mean("cpu_sys"),
            "rss_peak_mb": peak("rss"),
            "gpu_process_percent": mean("gpu_proc"),
            "gpu_system_percent": mean("gpu_sys"),
            "gpu_process_memory_mb": peak("gpu_mem"),
            "samples": len(self._samples["rss"]),
        }
