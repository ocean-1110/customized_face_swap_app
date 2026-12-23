"""Choose backend and model from benchmark results. Pure functions, no I/O.

Rules
-----
* Best backend for a model = lowest P95 latency (median breaks ties). P95 is
  used rather than the mean because a real-time pipeline is judged by its slow
  frames.
* Per-frame cost of a face model = its own median latency plus that of every
  model it needs each frame (``requires_per_frame``).
* Estimated frame time = fastest detector + face model + ``overhead_ms`` for
  alignment and compositing. The pipeline benchmark later replaces this
  estimate with a measurement.
* Among face models whose estimate fits the frame budget (1000 / fps_target),
  the one with the highest ``quality_prior`` wins. If none fits, the fastest is
  reported with ``meets_target = False``; the target is never claimed.
"""

from __future__ import annotations

from typing import Any

from ..models.catalog import CATALOG

DEFAULT_OVERHEAD_MS = 6.0
FACE_ROLES = ("swapper", "animator")


def best_backends(results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Fastest successful result per model key."""
    best: dict[str, dict[str, Any]] = {}
    for result in results:
        if not result.get("ok"):
            continue
        key = result["model"]
        current = best.get(key)
        if current is None or (result["p95_ms"], result["median_ms"]) < (current["p95_ms"], current["median_ms"]):
            best[key] = result
    return best


def _fastest(best: dict[str, dict[str, Any]], role: str) -> dict[str, Any] | None:
    candidates = [result for key, result in best.items() if CATALOG[key].role == role]
    return min(candidates, key=lambda result: (result["p95_ms"], result["median_ms"]), default=None)


def face_candidates(
    best: dict[str, dict[str, Any]], detector_ms: float, overhead_ms: float, budget_ms: float
) -> list[dict[str, Any]]:
    """One row per face model that can run, fastest first."""
    rows: list[dict[str, Any]] = []
    for key, result in best.items():
        entry = CATALOG[key]
        if entry.role not in FACE_ROLES:
            continue
        if entry.role == "animator" and not entry.requires_per_frame:
            continue  # helper model, counted through the model that needs it
        if any(dependency not in best for dependency in entry.requires_per_frame):
            continue
        model_ms = result["median_ms"] + sum(best[dep]["median_ms"] for dep in entry.requires_per_frame)
        p95_ms = result["p95_ms"] + sum(best[dep]["p95_ms"] for dep in entry.requires_per_frame)
        estimate = detector_ms + model_ms + overhead_ms
        rows.append(
            {
                "model": key,
                "backend": result["backend"],
                "model_ms": round(model_ms, 2),
                "model_p95_ms": round(p95_ms, 2),
                "estimated_frame_ms": round(estimate, 2),
                "estimated_fps": round(1000.0 / estimate, 1) if estimate > 0 else 0.0,
                "fits_budget": estimate <= budget_ms,
                "quality_prior": entry.quality_prior,
                "license_status": entry.license_status,
            }
        )
    rows.sort(key=lambda row: row["estimated_frame_ms"])
    return rows


def choose(
    results: list[dict[str, Any]],
    *,
    fps_target: float = 20.0,
    overhead_ms: float = DEFAULT_OVERHEAD_MS,
) -> dict[str, Any]:
    """Select detector, face model and their backends; explain the decision."""
    budget_ms = 1000.0 / fps_target
    best = best_backends(results)
    selection: dict[str, Any] = {
        "fps_target": fps_target,
        "budget_ms": round(budget_ms, 2),
        "overhead_ms": overhead_ms,
        "best_backend": {key: result["backend"] for key, result in best.items()},
        "detector": None,
        "landmarks": None,
        "verifier": None,
        "face_model": None,
        "candidates": [],
        "meets_target": False,
        "reasons": [],
    }

    for slot, role in (("detector", "detector"), ("landmarks", "landmarks")):
        fastest = _fastest(best, role)
        if fastest:
            selection[slot] = {
                "model": fastest["model"], "backend": fastest["backend"],
                "median_ms": fastest["median_ms"], "p95_ms": fastest["p95_ms"],
            }
    periodic = [r for k, r in best.items() if CATALOG[k].role == "embedder" and CATALOG[k].cadence == "periodic"]
    if periodic:
        verifier = min(periodic, key=lambda result: result["p95_ms"])
        selection["verifier"] = {
            "model": verifier["model"], "backend": verifier["backend"],
            "median_ms": verifier["median_ms"], "p95_ms": verifier["p95_ms"],
        }

    if selection["detector"] is None:
        selection["reasons"].append("No face detector ran successfully, so no pipeline can be selected.")
        return selection

    detector_ms = selection["detector"]["median_ms"]
    rows = face_candidates(best, detector_ms, overhead_ms, budget_ms)
    selection["candidates"] = rows
    if not rows:
        selection["reasons"].append("No face model ran successfully on any backend.")
        return selection

    fitting = [row for row in rows if row["fits_budget"]]
    if fitting:
        chosen = max(fitting, key=lambda row: (row["quality_prior"], -row["estimated_frame_ms"]))
        selection["meets_target"] = True
        selection["reasons"].append(
            f"{len(fitting)} of {len(rows)} face models fit the {budget_ms:.0f} ms frame budget "
            f"({fps_target:.0f} FPS); '{chosen['model']}' has the highest quality prior among them."
        )
    else:
        chosen = rows[0]
        selection["reasons"].append(
            f"No face model fits the {budget_ms:.0f} ms frame budget ({fps_target:.0f} FPS). "
            f"The fastest is '{chosen['model']}' on {chosen['backend']} at an estimated "
            f"{chosen['estimated_frame_ms']:.0f} ms per frame ({chosen['estimated_fps']:.1f} FPS). "
            "Phase 5 (INT8 quantisation, lower swap rate with frame reuse) or Phase 6 "
            "(a distilled person-specific model) is required to reach the target."
        )
    selection["face_model"] = chosen
    return selection
