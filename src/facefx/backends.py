"""Inference backends behind one small interface.

A :class:`Session` is created once and reused for every frame (batch size 1).
The same class serves the benchmark and, later, the application, so what is
measured is what runs.

Backend ids:
    ov-cpu      OpenVINO, CPU plugin, FP32 execution
    ov-gpu      OpenVINO, GPU plugin, FP16 execution (the plugin's default)
    ov-gpu-f32  OpenVINO, GPU plugin, FP32 execution
    ort-cpu     ONNX Runtime, CPU provider
    ort-dml     ONNX Runtime, DirectML provider
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import paths


@dataclass(frozen=True)
class BackendSpec:
    key: str
    runtime: str  # "openvino" | "onnxruntime"
    device: str  # "CPU" | "GPU" | "DML"
    precision: str  # execution precision hint; "" = runtime default
    label: str


BACKENDS: dict[str, BackendSpec] = {
    spec.key: spec
    for spec in (
        BackendSpec("ov-cpu", "openvino", "CPU", "", "OpenVINO CPU"),
        BackendSpec("ov-gpu", "openvino", "GPU", "f16", "OpenVINO GPU (FP16)"),
        BackendSpec("ov-gpu-f32", "openvino", "GPU", "f32", "OpenVINO GPU (FP32)"),
        BackendSpec("ort-cpu", "onnxruntime", "CPU", "", "ONNX Runtime CPU"),
        BackendSpec("ort-dml", "onnxruntime", "DML", "", "ONNX Runtime DirectML"),
    )
}

_ORT_DTYPES = {
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
    "tensor(double)": np.float64,
    "tensor(int64)": np.int64,
    "tensor(int32)": np.int32,
    "tensor(uint8)": np.uint8,
    "tensor(int8)": np.int8,
    "tensor(bool)": np.bool_,
}


class BackendUnsupported(RuntimeError):
    """This backend cannot run this model (wrong format, missing provider...)."""


@dataclass(frozen=True)
class TensorInfo:
    name: str
    shape: tuple[int, ...]
    dtype: np.dtype


def resolve_shape(dims: list[int | None], dynamic_hw: tuple[int, int]) -> tuple[int, ...]:
    """Replace dynamic dimensions: batch -> 1, then height / width from ``dynamic_hw``."""
    spatial = iter(dynamic_hw)
    resolved: list[int] = []
    for index, dim in enumerate(dims):
        if dim is not None and dim > 0:
            resolved.append(int(dim))
        elif index == 0:
            resolved.append(1)
        elif len(dims) == 4:
            resolved.append(int(next(spatial, 1)))
        else:
            resolved.append(1)
    return tuple(resolved)


def make_feeds(inputs: list[TensorInfo], seed: int = 0) -> dict[str, np.ndarray]:
    """Deterministic input tensors: same seed + same model = identical data on every backend."""
    feeds: dict[str, np.ndarray] = {}
    for info in inputs:
        rng = np.random.default_rng(seed + zlib.crc32(info.name.encode("utf-8")))
        if np.issubdtype(info.dtype, np.floating):
            data = rng.random(info.shape, dtype=np.float32).astype(info.dtype)
        elif info.dtype == np.bool_:
            data = np.ones(info.shape, dtype=np.bool_)
        else:
            data = np.zeros(info.shape, dtype=info.dtype)
        feeds[info.name] = np.ascontiguousarray(data)
    return feeds


class Session:
    """A loaded model on one backend. Use :func:`create_session`."""

    backend: BackendSpec
    inputs: list[TensorInfo]
    details: dict[str, Any]

    def run(self, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        raise NotImplementedError


def read_openvino_model(core: Any, path: Path, dynamic_hw: tuple[int, int]) -> tuple[Any, list[tuple[int, ...]]]:
    """Read a model (ONNX, TFLite or IR) and make every input shape static."""
    import openvino as ov

    model = core.read_model(str(path))
    shapes: dict[Any, Any] = {}
    resolved: list[tuple[int, ...]] = []
    for port in model.inputs:
        partial = port.get_partial_shape()
        dims = [None if dim.is_dynamic else dim.get_length() for dim in partial]
        shape = resolve_shape(dims, dynamic_hw)
        resolved.append(shape)
        if partial.is_dynamic:
            shapes[port] = ov.PartialShape(list(shape))
    if shapes:
        model.reshape(shapes)
    return model, resolved


class _OpenVinoSession(Session):
    def __init__(self, path: Path, spec: BackendSpec, dynamic_hw: tuple[int, int], threads: int) -> None:
        import openvino as ov

        core = ov.Core()
        model, resolved = read_openvino_model(core, path, dynamic_hw)

        config: dict[str, Any] = {"PERFORMANCE_HINT": "LATENCY"}
        if spec.device == "CPU":
            if threads > 0:
                config["INFERENCE_NUM_THREADS"] = threads
        else:
            if spec.precision:
                config["INFERENCE_PRECISION_HINT"] = spec.precision
            cache = paths.cache_dir()
            cache.mkdir(parents=True, exist_ok=True)
            config["CACHE_DIR"] = str(cache)

        compiled = core.compile_model(model, spec.device, config)
        self._request = compiled.create_infer_request()
        self._outputs = len(compiled.outputs)
        self.backend = spec
        self.inputs = [
            TensorInfo(port.get_any_name(), shape, np.dtype(port.get_element_type().to_dtype()))
            for port, shape in zip(compiled.inputs, resolved)
        ]
        self.details = {"runtime": f"openvino {ov.get_version()}", "device": spec.device}
        for prop in ("FULL_DEVICE_NAME",):
            try:
                self.details["device_name"] = core.get_property(spec.device, prop)
            except Exception:
                pass
        for prop in ("INFERENCE_PRECISION_HINT", "INFERENCE_NUM_THREADS"):
            try:
                self.details[prop.lower()] = str(compiled.get_property(prop))
            except Exception:
                pass

    def run(self, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        self._request.infer(feeds)
        return [self._request.get_output_tensor(index).data for index in range(self._outputs)]


class _OnnxRuntimeSession(Session):
    def __init__(self, path: Path, spec: BackendSpec, dynamic_hw: tuple[int, int], threads: int) -> None:
        import onnxruntime as ort

        if path.suffix.lower() != ".onnx":
            raise BackendUnsupported(f"ONNX Runtime cannot load {path.suffix} files")

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.log_severity_level = 3
        if spec.device == "DML":
            if "DmlExecutionProvider" not in ort.get_available_providers():
                raise BackendUnsupported("DmlExecutionProvider is not available in this onnxruntime build")
            # Required by the DirectML provider (ONNX Runtime documentation).
            options.enable_mem_pattern = False
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            providers: list[Any] = [("DmlExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"]
        else:
            if threads > 0:
                options.intra_op_num_threads = threads
            providers = ["CPUExecutionProvider"]

        self._session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
        active = self._session.get_providers()
        if spec.device == "DML" and active[0] != "DmlExecutionProvider":
            raise BackendUnsupported(f"DirectML did not initialise; session fell back to {active}")

        self.backend = spec
        self.inputs = []
        for node in self._session.get_inputs():
            dims = [dim if isinstance(dim, int) else None for dim in node.shape]
            dtype = _ORT_DTYPES.get(node.type)
            if dtype is None:
                raise BackendUnsupported(f"unsupported input type {node.type} for '{node.name}'")
            self.inputs.append(TensorInfo(node.name, resolve_shape(dims, dynamic_hw), np.dtype(dtype)))
        self._output_names = [node.name for node in self._session.get_outputs()]
        self.details = {"runtime": f"onnxruntime {ort.__version__}", "providers": active}

    def run(self, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        return self._session.run(self._output_names, feeds)


def create_session(
    model_path: str | Path,
    backend: str,
    *,
    dynamic_hw: tuple[int, int] = (320, 320),
    threads: int = 0,
) -> Session:
    """Load ``model_path`` on ``backend``. ``threads=0`` keeps the runtime default."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"model file not found: {path}")
    try:
        spec = BACKENDS[backend]
    except KeyError:
        raise BackendUnsupported(f"unknown backend '{backend}'. Known: {', '.join(BACKENDS)}") from None
    if spec.runtime == "openvino":
        return _OpenVinoSession(path, spec, dynamic_hw, threads)
    return _OnnxRuntimeSession(path, spec, dynamic_hw, threads)
