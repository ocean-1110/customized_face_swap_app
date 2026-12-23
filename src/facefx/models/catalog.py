"""Catalog of candidate models for Phase 2 evaluation.

Every entry records where the file comes from, how large it is and under what
terms it may be used. ``license_status`` is one of:

* ``permissive``  - licence allows this use; downloaded without a flag.
* ``restricted``  - non-commercial / research-only terms. Needs --accept-restricted.
* ``unclear``     - no licence published with the weights. Needs --accept-restricted.

``license_checked`` says how the licence was established on 2026-12-21:
``upstream-file`` (the LICENSE file in the upstream repository was read),
``upstream-statement`` (a statement in the upstream README), or ``unverified``.

``quality_prior`` is a provisional ranking (higher is better) taken from the
models' published resolution and reported behaviour. It is NOT measured by this
project and must be confirmed by eye in Phase 4.
"""

from __future__ import annotations

from dataclasses import dataclass, field

_FF = "https://github.com/facefusion/facefusion-assets/releases/download"

ROLES = ("detector", "landmarks", "embedder", "swapper", "animator")


@dataclass(frozen=True)
class ModelEntry:
    key: str
    role: str
    filename: str
    url: str
    size_bytes: int
    license: str
    license_status: str
    license_checked: str
    source: str
    notes: str = ""
    sha256: str = ""
    # Member to extract when ``filename`` is an archive (MediaPipe .task files are zips).
    archive_member: str = ""
    # Used for input dimensions the model leaves dynamic (height / width).
    dynamic_hw: tuple[int, int] = (320, 320)
    # Only "per-frame" models count against the frame budget; "once" models run
    # one time for the reference identity, "periodic" ones every N frames.
    cadence: str = "per-frame"
    quality_prior: int = 0
    resolution: int = 0
    # Extra per-frame models this one needs (their latency is added to its own).
    requires_per_frame: tuple[str, ...] = field(default_factory=tuple)

    @property
    def model_filename(self) -> str:
        """File that is actually loaded for inference."""
        return self.archive_member or self.filename

    @property
    def needs_acceptance(self) -> bool:
        return self.license_status != "permissive"


_INSIGHTFACE_TERMS = (
    "InsightFace models: non-commercial research use only; commercial use needs a "
    "licence from InsightFace"
)

CATALOG: dict[str, ModelEntry] = {
    entry.key: entry
    for entry in (
        # ---------------------------------------------------------------- detectors
        ModelEntry(
            key="yunet",
            role="detector",
            filename="face_detection_yunet_2023mar.onnx",
            sha256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
            url="https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
            size_bytes=232_589,
            license="MIT",
            license_status="permissive",
            license_checked="upstream-file",
            source="OpenCV Zoo (opencv/opencv_zoo, models/face_detection_yunet)",
            notes="Box + 5 landmarks. Fixed 640x640 input.",
            dynamic_hw=(640, 640),
        ),
        ModelEntry(
            key="scrfd_2.5g",
            role="detector",
            filename="scrfd_2.5g.onnx",
            sha256="2c07342347cef21a619c49dd5664fb8c09570ae9eda5bff3e385c11eafc45ada",
            url=f"{_FF}/models-3.0.0/scrfd_2.5g.onnx",
            size_bytes=3_295_067,
            license=_INSIGHTFACE_TERMS,
            license_status="restricted",
            license_checked="upstream-statement",
            source="InsightFace SCRFD, ONNX hosted by facefusion-assets",
            notes="Box + 5 landmarks. Dynamic input size; benchmarked at 320x320.",
            dynamic_hw=(320, 320),
        ),
        # ---------------------------------------------------------------- landmarks
        ModelEntry(
            key="mp_face_landmarks",
            role="landmarks",
            filename="face_landmarker.task",
            sha256="64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
            archive_member="face_landmarks_detector.tflite",
            url="https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
            size_bytes=3_758_596,
            license="Apache-2.0 (MediaPipe model card)",
            license_status="permissive",
            license_checked="unverified",
            source="Google MediaPipe Face Landmarker",
            notes="478 landmarks incl. eyes, eyebrows, irises; 256x256 crop. TFLite, so "
            "OpenVINO only (ONNX Runtime cannot read it). Used for region mode.",
            dynamic_hw=(256, 256),
        ),
        ModelEntry(
            key="2dfan4",
            role="landmarks",
            filename="2dfan4.onnx",
            sha256="678c6fa539d52335a31c980feefdf4a6e02d781d83dce00af8a894f114557285",
            url=f"{_FF}/models-3.0.0/2dfan4.onnx",
            size_bytes=97_904_803,
            license="BSD-3-Clause (face-alignment, A. Bulat)",
            license_status="unclear",
            license_checked="unverified",
            source="face-alignment 2DFAN-4, ONNX hosted by facefusion-assets",
            notes="68 landmarks, 256x256 crop. Large for a landmark model.",
            dynamic_hw=(256, 256),
        ),
        # ---------------------------------------------------------------- embedders
        ModelEntry(
            key="sface",
            role="embedder",
            filename="face_recognition_sface_2021dec.onnx",
            sha256="0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
            url="https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx",
            size_bytes=38_696_353,
            license="Apache-2.0",
            license_status="permissive",
            license_checked="upstream-file",
            source="OpenCV Zoo (opencv/opencv_zoo, models/face_recognition_sface)",
            notes="128-d embedding, 112x112. For authorised-participant verification.",
            dynamic_hw=(112, 112),
            cadence="periodic",
        ),
        ModelEntry(
            key="arcface_w600k_r50",
            role="embedder",
            filename="arcface_w600k_r50.onnx",
            sha256="f1f79dc3b0b79a69f94799af1fffebff09fbd78fd96a275fd8f0cbbea23270d1",
            url=f"{_FF}/models-3.0.0/arcface_w600k_r50.onnx",
            size_bytes=174_388_474,
            license=_INSIGHTFACE_TERMS,
            license_status="restricted",
            license_checked="upstream-statement",
            source="InsightFace buffalo_l recognition model, hosted by facefusion-assets",
            notes="512-d identity embedding of the reference face. Runs once per reference "
            "image, so it does not count against the frame budget.",
            dynamic_hw=(112, 112),
            cadence="once",
        ),
        # ---------------------------------------------------------------- swappers
        ModelEntry(
            key="inswapper_128",
            role="swapper",
            filename="inswapper_128.onnx",
            sha256="a290273ed497312095dac48cdef20feec9d5208298223dd01288ab202b54bea7",
            url=f"{_FF}/models-3.0.0/inswapper_128.onnx",
            size_bytes=555_303_150,
            license=_INSIGHTFACE_TERMS + "; no redistribution licence (official "
            "Hugging Face repository was disabled at the author's request)",
            license_status="restricted",
            license_checked="upstream-statement",
            source="InsightFace inswapper, hosted by facefusion-assets",
            notes="128x128, FP32 weights.",
            dynamic_hw=(128, 128),
            quality_prior=70,
            resolution=128,
        ),
        ModelEntry(
            key="inswapper_128_fp16",
            role="swapper",
            filename="inswapper_128_fp16.onnx",
            sha256="c4eccca86ad177586c85c28bf1a64a9d9ed237e283a15818d831f7facfd3f420",
            url=f"{_FF}/models-3.0.0/inswapper_128_fp16.onnx",
            size_bytes=277_680_829,
            license=_INSIGHTFACE_TERMS + "; no redistribution licence",
            license_status="restricted",
            license_checked="upstream-statement",
            source="InsightFace inswapper (FP16 weights), hosted by facefusion-assets",
            notes="128x128, FP16 weights: half the file size and memory.",
            dynamic_hw=(128, 128),
            quality_prior=69,
            resolution=128,
        ),
        ModelEntry(
            key="hyperswap_1a_256",
            role="swapper",
            filename="hyperswap_1a_256.onnx",
            sha256="c0e98a8a03a238f461ed3d2570e426b49f46745ee400854a60dceeb70c246add",
            url=f"{_FF}/models-3.3.0/hyperswap_1a_256.onnx",
            size_bytes=402_742_682,
            license="No licence file in facefusion-assets; FaceFusion code is OpenRAIL-AS",
            license_status="unclear",
            license_checked="upstream-file",
            source="FaceFusion HyperSwap",
            notes="256x256.",
            dynamic_hw=(256, 256),
            quality_prior=90,
            resolution=256,
        ),
        ModelEntry(
            key="simswap_256",
            role="swapper",
            filename="simswap_256.onnx",
            sha256="5b6374b2ffab838588d4f0c32dc7ed5bb8d99237d755a663ed02ee265a1714fb",
            url=f"{_FF}/models-3.0.0/simswap_256.onnx",
            size_bytes=220_368_724,
            license="CC BY-NC 4.0 (SimSwap)",
            license_status="restricted",
            license_checked="upstream-file",
            source="SimSwap (neuralchen/SimSwap), ONNX hosted by facefusion-assets",
            notes="256x256.",
            dynamic_hw=(256, 256),
            quality_prior=65,
            resolution=256,
        ),
        ModelEntry(
            key="ghost_1_256",
            role="swapper",
            filename="ghost_1_256.onnx",
            sha256="4eac28021ae80128e9262080cf0da850e3190e41862650c9e805f9a516b3e924",
            url=f"{_FF}/models-3.0.0/ghost_1_256.onnx",
            size_bytes=514_902_950,
            license="Apache-2.0 (ai-forever/ghost); its identity input still comes from an "
            "ArcFace embedder",
            license_status="unclear",
            license_checked="upstream-file",
            source="GHOST (ai-forever/ghost), ONNX hosted by facefusion-assets",
            notes="256x256. Smallest GHOST variant (1 block).",
            dynamic_hw=(256, 256),
            quality_prior=60,
            resolution=256,
        ),
        ModelEntry(
            key="hififace_unofficial_256",
            role="swapper",
            filename="hififace_unofficial_256.onnx",
            sha256="9de9751617976195114d7f067b9b6cf933748363355cf473cab2da57a739c2ef",
            url=f"{_FF}/models-3.1.0/hififace_unofficial_256.onnx",
            size_bytes=203_784_742,
            license="Unofficial re-implementation; no licence published with the weights",
            license_status="unclear",
            license_checked="unverified",
            source="HifiFace (unofficial), hosted by facefusion-assets",
            notes="256x256.",
            dynamic_hw=(256, 256),
            quality_prior=55,
            resolution=256,
        ),
        ModelEntry(
            key="uniface_256",
            role="swapper",
            filename="uniface_256.onnx",
            sha256="eb5ce2af024cddf88ecb93b24e29a6eb44e354aba7d3319e84d29dcd868820f3",
            url=f"{_FF}/models-3.0.0/uniface_256.onnx",
            size_bytes=406_964_143,
            license="No licence published with the weights",
            license_status="unclear",
            license_checked="unverified",
            source="UniFace, hosted by facefusion-assets",
            notes="256x256.",
            dynamic_hw=(256, 256),
            quality_prior=50,
            resolution=256,
        ),
        # ---------------------------------------------------------------- animators
        ModelEntry(
            key="live_portrait_generator",
            role="animator",
            filename="live_portrait_generator.onnx",
            sha256="db9274114fed504226c5921fc736b9558505e68682e7448631aea7b62cb3048a",
            url=f"{_FF}/models-3.0.0/live_portrait_generator.onnx",
            size_bytes=222_263_347,
            license="LivePortrait code MIT; weights' terms not published with this ONNX",
            license_status="unclear",
            license_checked="unverified",
            source="LivePortrait (KwaiVGI), ONNX hosted by facefusion-assets",
            notes="Expression-driven portrait animation: warps and renders the reference "
            "portrait from motion key points. Needs the motion extractor every frame.",
            dynamic_hw=(256, 256),
            quality_prior=80,
            resolution=512,
            requires_per_frame=("live_portrait_motion_extractor",),
        ),
        ModelEntry(
            key="live_portrait_motion_extractor",
            role="animator",
            filename="live_portrait_motion_extractor.onnx",
            sha256="ef4a00ff50d5d864994eeecb226dc3b298e62afacec8fa4fc8b912835ec4b0ab",
            url=f"{_FF}/models-3.0.0/live_portrait_motion_extractor.onnx",
            size_bytes=112_636_642,
            license="LivePortrait code MIT; weights' terms not published with this ONNX",
            license_status="unclear",
            license_checked="unverified",
            source="LivePortrait (KwaiVGI), ONNX hosted by facefusion-assets",
            notes="Extracts expression and pose from the webcam face, every frame.",
            dynamic_hw=(256, 256),
            resolution=256,
        ),
    )
}

# Considered and left out of the benchmark, with the reason (see docs/model-selection.md).
EXCLUDED: dict[str, str] = {
    "blendswap_256": "1.66 GB ONNX file: not a lightweight model by any measure.",
    "diffusion-based swappers": "Hundreds of ms to seconds per frame even on a discrete GPU.",
    "GFPGAN / CodeFormer restoration": "Heavy restoration networks; excluded by the brief.",
    "person-specific autoencoder (DeepFaceLab DFM)": "No pretrained weights can exist for "
    "two private identities; needs days of training on a strong GPU. Evaluated on paper "
    "only, see Phase 6.",
}


def by_role(role: str) -> list[ModelEntry]:
    return [entry for entry in CATALOG.values() if entry.role == role]


def get(key: str) -> ModelEntry:
    try:
        return CATALOG[key]
    except KeyError:
        raise KeyError(f"unknown model '{key}'. Known: {', '.join(CATALOG)}") from None
