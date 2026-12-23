"""End-to-end frame pipeline timing for one detector + one face model.

Runs the same per-frame work the application will do, stage by stage:

    pre_detect  resize the frame and build the detector input tensor
    detect      detector inference
    align       affine-warp the face to the model's input crop, build the tensor
    swap        face model inference
    composite   warp the result back and blend it into the frame with a soft mask
    display     BGR -> RGB conversion for the preview widget

Without ``--camera`` the input is a deterministic synthetic 1280x720 frame, so
runs are repeatable and need no biometric data; the face position is fixed.
What is NOT included in that mode: camera exposure/transfer delay, decoding of
the detector's raw outputs, and the screen's own refresh delay.

With ``--camera N`` real frames are read from that webcam and the camera's
delivered frame rate is reported next to the processing latency.

The result is printed as one line: ``FACEFX_RESULT <json>``.
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import cv2
import numpy as np

from .worker import RESULT_MARKER, parse_hw

STAGES = ("pre_detect", "detect", "align", "swap", "composite", "display")


def synthetic_frame(width: int, height: int, seed: int = 0) -> np.ndarray:
    """Deterministic BGR test frame (gradient + noise). Contains no real face."""
    rng = np.random.default_rng(seed)
    ramp_x = np.linspace(40, 200, width, dtype=np.float32)[None, :, None]
    ramp_y = np.linspace(0, 40, height, dtype=np.float32)[:, None, None]
    noise = rng.integers(0, 24, size=(height, width, 3)).astype(np.float32)
    return np.clip(ramp_x + ramp_y + noise, 0, 255).astype(np.uint8)


def face_transform(frame_w: int, frame_h: int, crop: int) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Frame -> crop affine for a centred face 45 % of the frame height, and its ROI."""
    side = int(frame_h * 0.45)
    left, top = (frame_w - side) // 2, (frame_h - side) // 2
    scale = crop / side
    matrix = np.array([[scale, 0.0, -left * scale], [0.0, scale, -top * scale]], dtype=np.float32)
    return matrix, (left, top, side, side)


def soft_mask(crop: int) -> np.ndarray:
    """Feathered square mask in crop space, values 0..1."""
    mask = np.zeros((crop, crop), dtype=np.float32)
    border = max(2, crop // 8)
    mask[border:-border, border:-border] = 1.0
    kernel = max(3, (crop // 8) | 1)
    return cv2.GaussianBlur(mask, (kernel, kernel), 0)


def _image_inputs(session: Any) -> list[Any]:
    return [info for info in session.inputs if len(info.shape) == 4 and info.shape[1] == 3]


def _to_blob(image: np.ndarray, info: Any, scale: float) -> np.ndarray:
    """HWC uint8 -> NCHW tensor of the input's dtype."""
    blob = image.transpose(2, 0, 1)[None].astype(np.float32)
    if scale != 1.0:
        blob *= scale
    return np.ascontiguousarray(blob.astype(info.dtype, copy=False))


def _first_image_output(outputs: list[np.ndarray]) -> np.ndarray | None:
    for output in outputs:
        if output.ndim == 4 and output.shape[1] == 3:
            return output
    return None


def _open_camera(index: int, width: int, height: int) -> tuple[Any, dict[str, Any]]:
    capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not capture.isOpened():
        raise RuntimeError(f"camera {index} could not be opened")
    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    capture.set(cv2.CAP_PROP_FPS, 30)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    ok, frame = capture.read()
    if not ok or frame is None:
        capture.release()
        raise RuntimeError(f"camera {index} opened but returned no frame")
    info = {"index": index, "width": int(frame.shape[1]), "height": int(frame.shape[0])}
    return capture, info


def run(args: argparse.Namespace) -> dict[str, Any]:
    from ..backends import create_session, make_feeds
    from .stats import summarize
    from .sysmon import SystemMonitor

    result: dict[str, Any] = {
        "ok": False,
        "detector": {"path": args.detector_path, "backend": args.detector_backend},
        "swap": {"path": args.swap_path, "backend": args.swap_backend},
        "detect_every": args.detect_every,
    }
    capture = None
    try:
        detector = create_session(
            args.detector_path, args.detector_backend, dynamic_hw=parse_hw(args.detector_hw), threads=args.threads
        )
        swapper = create_session(
            args.swap_path, args.swap_backend, dynamic_hw=parse_hw(args.swap_hw), threads=args.threads
        )
        det_images, swap_images = _image_inputs(detector), _image_inputs(swapper)
        if not det_images or not swap_images:
            raise RuntimeError("both models need an image input shaped (1, 3, H, W)")
        det_info, swap_info = det_images[0], swap_images[0]
        det_h, det_w = det_info.shape[2], det_info.shape[3]
        crop = swap_info.shape[2]
        det_feeds = make_feeds(detector.inputs, args.seed)
        swap_feeds = make_feeds(swapper.inputs, args.seed)

        frame_w, frame_h = parse_hw(args.frame)[::-1] if "x" in args.frame else (1280, 720)
        if args.camera >= 0:
            capture, camera = _open_camera(args.camera, frame_w, frame_h)
            frame_w, frame_h = camera["width"], camera["height"]
            result["camera"] = camera
        base = synthetic_frame(frame_w, frame_h, args.seed)
        result["frame"] = [frame_w, frame_h]
        result["crop"] = crop

        matrix, (left, top, side_w, side_h) = face_transform(frame_w, frame_h, crop)
        inverse = cv2.invertAffineTransform(matrix)
        roi_inverse = inverse.copy()
        roi_inverse[:, 2] -= (left, top)
        mask = soft_mask(crop)

        times: dict[str, list[float]] = {stage: [] for stage in STAGES}
        totals: list[float] = []
        intervals: list[float] = []
        clock = time.perf_counter
        monitor = SystemMonitor()
        last_frame_at = None
        deadline = None

        for index in range(args.warmup + args.iters):
            timed = index >= args.warmup
            if index == args.warmup:
                monitor.start()
                deadline = clock() + args.max_seconds
                last_frame_at = None

            if capture is not None:
                ok, frame = capture.read()
                if not ok or frame is None:
                    raise RuntimeError("camera stopped delivering frames")
                now = clock()
                if timed and last_frame_at is not None:
                    intervals.append((now - last_frame_at) * 1000.0)
                last_frame_at = now
            else:
                frame = base.copy()

            t0 = clock()
            run_detector = index % args.detect_every == 0
            if run_detector:
                small = cv2.resize(frame, (det_w, det_h), interpolation=cv2.INTER_LINEAR)
                det_feeds[det_info.name] = _to_blob(small, det_info, 1.0)
            t1 = clock()
            if run_detector:
                detector.run(det_feeds)
            t2 = clock()
            aligned = cv2.warpAffine(frame, matrix, (crop, crop), flags=cv2.INTER_LINEAR)
            swap_feeds[swap_info.name] = _to_blob(aligned[:, :, ::-1], swap_info, 1.0 / 255.0)
            t3 = clock()
            outputs = swapper.run(swap_feeds)
            t4 = clock()
            image = _first_image_output(outputs)
            if image is None:
                face = aligned
            else:
                face = np.clip(image[0].astype(np.float32).transpose(1, 2, 0) * 255.0, 0, 255)
                face = face.astype(np.uint8)[:, :, ::-1]
                if face.shape[0] != crop:
                    face = cv2.resize(face, (crop, crop), interpolation=cv2.INTER_LINEAR)
            warped = cv2.warpAffine(np.ascontiguousarray(face), roi_inverse, (side_w, side_h), flags=cv2.INTER_LINEAR)
            alpha = cv2.warpAffine(mask, roi_inverse, (side_w, side_h), flags=cv2.INTER_LINEAR)[:, :, None]
            region = frame[top : top + side_h, left : left + side_w]
            blended = region.astype(np.float32) * (1.0 - alpha) + warped.astype(np.float32) * alpha
            region[:] = blended.astype(np.uint8)
            t5 = clock()
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            t6 = clock()

            if timed:
                marks = (t0, t1, t2, t3, t4, t5, t6)
                for stage, (begin, end) in zip(STAGES, zip(marks, marks[1:])):
                    times[stage].append((end - begin) * 1000.0)
                totals.append((t6 - t0) * 1000.0)
                if deadline is not None and t6 > deadline and len(totals) >= 30:
                    break

        usage = monitor.stop()
        result["stages"] = {stage: summarize(values) for stage, values in times.items()}
        result["total"] = summarize(totals)
        if intervals:
            interval = summarize(intervals)
            result["camera"]["frame_interval_ms"] = interval["mean_ms"]
            result["camera"]["delivered_fps"] = interval["fps"]
        result.update(usage)
        result["ok"] = True
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"[:600]
    finally:
        if capture is not None:
            capture.release()
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Time the full per-frame pipeline.")
    parser.add_argument("--detector-path", required=True)
    parser.add_argument("--detector-backend", required=True)
    parser.add_argument("--detector-hw", default="640x640")
    parser.add_argument("--swap-path", required=True)
    parser.add_argument("--swap-backend", required=True)
    parser.add_argument("--swap-hw", default="128x128")
    parser.add_argument("--frame", default="720x1280", help="HEIGHTxWIDTH of the synthetic frame")
    parser.add_argument("--detect-every", type=int, default=1)
    parser.add_argument("--camera", type=int, default=-1, help="webcam index; -1 = synthetic frames")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--max-seconds", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args(argv)
    args.detect_every = max(1, args.detect_every)
    print(RESULT_MARKER + json.dumps(run(args)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
