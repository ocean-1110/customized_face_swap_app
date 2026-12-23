"""Benchmark one model on one backend, in its own process.

The runner starts this module once per (model, backend) pair. A separate
process gives each measurement a clean memory baseline and means a driver
crash or a hang in one backend cannot take the whole benchmark down.

The result is printed as one line: ``FACEFX_RESULT <json>``.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any

import psutil

RESULT_MARKER = "FACEFX_RESULT "
MIN_TIMED_ITERATIONS = 10
WARMUP_BUDGET_S = 5.0


def parse_hw(text: str) -> tuple[int, int]:
    height, _, width = text.lower().partition("x")
    return int(height), int(width)


def run(
    model_path: str,
    backend: str,
    *,
    dynamic_hw: tuple[int, int],
    warmup: int,
    iterations: int,
    max_seconds: float,
    seed: int,
    threads: int,
) -> dict[str, Any]:
    # Imported here so that an import failure is reported as a result, not a crash.
    from ..backends import BackendUnsupported, create_session, make_feeds
    from .stats import summarize
    from .sysmon import SystemMonitor

    result: dict[str, Any] = {"ok": False, "backend": backend, "model_path": model_path}
    process = psutil.Process(os.getpid())
    rss_before = process.memory_info().rss / 2**20

    try:
        started = time.perf_counter()
        session = create_session(model_path, backend, dynamic_hw=dynamic_hw, threads=threads)
        result["load_ms"] = round((time.perf_counter() - started) * 1000, 1)
        result["details"] = session.details
        result["inputs"] = {info.name: [list(info.shape), str(info.dtype)] for info in session.inputs}

        feeds = make_feeds(session.inputs, seed)

        started = time.perf_counter()
        outputs = session.run(feeds)
        result["first_infer_ms"] = round((time.perf_counter() - started) * 1000, 1)
        result["outputs"] = [list(output.shape) for output in outputs]
        # Slow models stop warming up after WARMUP_BUDGET_S (at least 2 runs in total).
        warmup_deadline = time.perf_counter() + WARMUP_BUDGET_S
        warmup_done = 1
        while warmup_done < warmup and (warmup_done < 2 or time.perf_counter() < warmup_deadline):
            session.run(feeds)
            warmup_done += 1

        monitor = SystemMonitor()
        monitor.start()
        latencies: list[float] = []
        clock = time.perf_counter
        loop_started = clock()
        deadline = loop_started + max_seconds
        for index in range(iterations):
            tick = clock()
            session.run(feeds)
            tock = clock()
            latencies.append((tock - tick) * 1000.0)
            if tock > deadline and index + 1 >= MIN_TIMED_ITERATIONS:
                break
        wall_s = clock() - loop_started
        usage = monitor.stop()

        result.update(summarize(latencies))
        result["wall_s"] = round(wall_s, 2)
        result["warmup"] = warmup_done
        result["rss_before_mb"] = round(rss_before, 1)
        result.update(usage)
        result["ok"] = True
    except BackendUnsupported as exc:
        result.update(error=str(exc), unsupported=True)
    except Exception as exc:  # model/driver failures are data for the report
        result.update(error=f"{type(exc).__name__}: {exc}"[:600], unsupported=False)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--dynamic-hw", default="320x320")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--max-seconds", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args(argv)

    result = run(
        args.model_path,
        args.backend,
        dynamic_hw=parse_hw(args.dynamic_hw),
        warmup=args.warmup,
        iterations=args.iters,
        max_seconds=args.max_seconds,
        seed=args.seed,
        threads=args.threads,
    )
    print(RESULT_MARKER + json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
