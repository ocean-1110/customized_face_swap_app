"""Static model complexity: parameters and multiply-accumulate operations.

These numbers depend only on the model file and its input size, not on the
computer, so they are valid for the target laptop even when computed on the
development machine. MACs are counted for convolutions, transposed
convolutions and matrix multiplications (which dominate these networks);
activations, normalisation and resampling are not counted.

    python -m facefx.models.complexity
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from .. import paths
from ..backends import read_openvino_model
from .catalog import CATALOG
from .download import is_present, local_path


def _static(port: Any) -> list[int] | None:
    partial = port.get_partial_shape()
    if partial.is_dynamic:
        return None
    return [dim.get_length() for dim in partial]


def measure(path: Path, dynamic_hw: tuple[int, int]) -> dict[str, Any]:
    """Parameter count and MACs for one forward pass at batch size 1."""
    import openvino as ov

    model, shapes = read_openvino_model(ov.Core(), path, dynamic_hw)
    macs = 0
    parameters = 0
    uncounted = 0
    for op in model.get_ordered_ops():
        kind = op.get_type_name()
        if kind == "Constant":
            if op.get_output_element_type(0).is_real():
                parameters += math.prod(op.get_output_shape(0))
            continue
        if kind not in {
            "Convolution", "GroupConvolution", "ConvolutionBackpropData",
            "GroupConvolutionBackpropData", "MatMul",
        }:
            continue
        data, weights, out = _static(op.input(0)), _static(op.input(1)), _static(op.output(0))
        if data is None or weights is None or out is None:
            uncounted += 1
            continue
        kernel = math.prod(weights[2:])
        if kind == "Convolution":  # weights [O, I, k...]
            macs += math.prod(out) * weights[1] * kernel
        elif kind == "GroupConvolution":  # weights [G, O/G, I/G, k...]
            macs += math.prod(out) * weights[2] * math.prod(weights[3:])
        elif kind == "ConvolutionBackpropData":  # weights [I, O, k...]
            macs += math.prod(data) * weights[1] * kernel
        elif kind == "GroupConvolutionBackpropData":  # weights [G, I/G, O/G, k...]
            macs += math.prod(data) * weights[2] * math.prod(weights[3:])
        else:  # MatMul: every output element sums over the shared inner dimension
            macs += math.prod(out) * data[-1]
    return {
        "parameters_m": round(parameters / 1e6, 2),
        "gmacs": round(macs / 1e9, 3),
        "input_shapes": [list(shape) for shape in shapes],
        "uncounted_ops": uncounted,
    }


def measure_catalog(keys: list[str] | None = None) -> dict[str, dict[str, Any]]:
    """Complexity of the downloaded catalog models (all, or only ``keys``)."""
    results: dict[str, dict[str, Any]] = {}
    for entry in CATALOG.values():
        if not is_present(entry) or (keys is not None and entry.key not in keys):
            continue
        try:
            results[entry.key] = measure(local_path(entry), entry.dynamic_hw)
        except Exception as exc:
            results[entry.key] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Parameters and MACs of downloaded models.")
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args(argv)
    results = measure_catalog()
    print(f"{'model':32} {'params (M)':>10} {'GMACs':>9}  input")
    for key, item in results.items():
        if "error" in item:
            print(f"{key:32} ERROR {item['error']}")
        else:
            print(f"{key:32} {item['parameters_m']:10.2f} {item['gmacs']:9.3f}  {item['input_shapes']}")
    if not args.no_save:
        out = paths.reports_dir() / "complexity.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
