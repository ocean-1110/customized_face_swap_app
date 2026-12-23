"""Latency statistics."""

from __future__ import annotations

import numpy as np


def summarize(latencies_ms: list[float]) -> dict[str, float]:
    """Mean / median / percentiles of per-iteration latencies in milliseconds."""
    if not latencies_ms:
        raise ValueError("no latency samples")
    data = np.asarray(latencies_ms, dtype=np.float64)
    mean = float(data.mean())
    return {
        "iterations": int(data.size),
        "mean_ms": round(mean, 3),
        "median_ms": round(float(np.median(data)), 3),
        "p95_ms": round(float(np.percentile(data, 95)), 3),
        "p99_ms": round(float(np.percentile(data, 99)), 3),
        "min_ms": round(float(data.min()), 3),
        "max_ms": round(float(data.max()), 3),
        "std_ms": round(float(data.std()), 3),
        "fps": round(1000.0 / mean, 2) if mean > 0 else 0.0,
    }
