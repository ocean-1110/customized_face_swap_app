# Model selection report

Status on 2026-12-21: **provisional.** Model complexity is measured and final.
Inference latency has to be measured on the laptop (Intel Core i7-11700,
UHD Graphics 750); the development machine is a different computer, so its
latencies are not used. The final choice is made by `scripts\benchmark.ps1`
on the laptop and written to `reports\benchmark_report.md`.

## 1. What was measured so far

Parameters and multiply-accumulate operations (MACs) per frame are properties
of the model file and its input size. They are the same on every computer, so
these figures are valid for the laptop. Measured with
`python -m facefx.models.complexity` (convolutions, transposed convolutions and
matrix multiplications; checked against ArcFace R50, published as about
6.3 GFLOPs, measured 6.31).

| Model | Role | File | Params | GMACs per frame | Input | Runs |
|---|---|---|---|---|---|---|
| yunet | face detector | 0.2 MB | 0.05 M | 0.34 | 640x640 | every frame |
| scrfd_2.5g | face detector | 3.1 MB | 0.82 M | 0.86 | 320x320 | every frame |
| mp_face_landmarks | 478 landmarks | 3.6 MB | 1.20 M | 0.11 | 256x256 | every frame (region mode) |
| 2dfan4 | 68 landmarks | 93 MB | 24.4 M | 25.2 | 256x256 | every frame |
| sface | identity check | 37 MB | 9.7 M | 0.57 | 112x112 | every N frames |
| arcface_w600k_r50 | reference identity | 166 MB | 43.6 M | 6.31 | 112x112 | once per reference image |
| **ghost_1_256** | face swap | 491 MB | 128.6 M | **16.3** | 256x256 | every frame |
| **hyperswap_1a_256** | face swap | 384 MB | 201.3 M | **31.9** | 256x256 | every frame |
| hififace_unofficial_256 | face swap | 194 MB | 50.9 M | 59.1 | 256x256 | every frame |
| simswap_256 | face swap | 210 MB | 55.1 M | 62.8 | 256x256 | every frame |
| inswapper_128 / _fp16 | face swap | 530 / 265 MB | 138.3 M | 174.6 | 128x128 | every frame |
| uniface_256 | face swap | 388 MB | 101.6 M | 314.9 | 256x256 | every frame |
| live_portrait_generator | portrait animation | 212 MB | 105.3 M | 616.8 | feature volume | every frame |
| live_portrait_motion_extractor | portrait animation | 107 MB | 28.1 M | 5.8 | 256x256 | every frame |

Findings:

1. **The best-known model is the most expensive practical one.** inswapper_128
   needs 174.6 GMACs for a 128-pixel face: 10.7 times ghost_1_256 and 5.5 times
   hyperswap_1a_256, which both produce 256-pixel faces. Choosing it because it
   is popular would have been wrong for a CPU / integrated-GPU machine.
2. **Expression-driven portrait animation is out of reach here.** LivePortrait's
   generator alone needs 616.8 GMACs per frame, 38 times ghost_1_256, plus 5.8
   for the motion extractor.
3. **Detection, landmarks and identity verification are cheap.** Together
   (yunet + mp_face_landmarks + sface) they need about 1 GMAC. The face model is
   the whole problem: it is 94 to 99 % of the per-frame work.
4. 2dfan4 is 220 times the cost of the MediaPipe landmark model and gives fewer
   points. It is not a candidate for region mode.

## 2. The five approaches compared

| Approach | Candidates | Pretrained weights | Per-frame cost | Custom training | Verdict |
|---|---|---|---|---|---|
| Compact ONNX face-swap models | ghost_1_256, hyperswap_1a_256, simswap_256, hififace, inswapper_128, uniface_256 | yes | 16 to 315 GMACs | none | **Baseline.** Benchmark the lightest: ghost_1_256, hyperswap_1a_256. |
| Lightweight landmarks and tracking | yunet, scrfd_2.5g, mp_face_landmarks | yes | 0.1 to 0.9 GMACs | none | **Use** yunet + mp_face_landmarks. They do not change identity by themselves; they feed alignment, region mode and tracking. |
| Expression-driven portrait animation | LivePortrait | yes | 623 GMACs | none | **Rejected** on cost. Also renders the reference photo rather than the live face, so lighting and head pose come from the photo. |
| Small identity-conditioned networks | ghost_1_256 is the smallest published one | yes | 16 GMACs | none | Same as row 1; nothing smaller is published with weights. |
| Person-specific autoencoder | DeepFaceLab-style model for exactly two people; or a student distilled from a swap model above | **no** (cannot exist for private identities) | by design, e.g. 2 to 5 GMACs | days on a strong GPU, or hours on a rented one | **Phase 6 option.** The only route that truly lowers the per-frame work. Not feasible to train on the UHD 750. |

Left out of the benchmark: blendswap_256 (1.66 GB file), diffusion-based
swappers, GFPGAN / CodeFormer restoration (heavy, excluded by the brief).

## 3. What to expect on the laptop (estimate, not a measurement)

A rule of thumb for an 8-core AVX-512 desktop CPU running FP32 convolutions in
OpenVINO is very roughly 0.2 to 0.4 GMACs per millisecond. This is my own
approximation and the benchmark replaces it.

| Face model | GMACs | Rough FP32 CPU latency | Rough FPS |
|---|---|---|---|
| ghost_1_256 | 16.3 | 40 to 80 ms | 12 to 25 |
| hyperswap_1a_256 | 31.9 | 80 to 160 ms | 6 to 12 |
| simswap_256 / hififace | about 60 | 150 to 300 ms | 3 to 7 |
| inswapper_128 | 174.6 | 450 to 900 ms | 1 to 2 |

So 20 to 30 FPS is **not assured** with any pretrained model at FP32. The
realistic routes to it, in order of effort:

1. INT8 quantisation of ghost_1_256 or hyperswap_1a_256 with NNCF. The
   i7-11700 has AVX-512 VNNI, the instruction set INT8 convolutions use; a
   speed-up of 2 to 4 times is typical. Needs a few hundred face crops for
   calibration and no training.
2. Bounded asynchronous processing: show camera frames at full rate and update
   the face at the rate the model allows, always using the newest frame, so
   delay never accumulates.
3. A distilled person-specific student model (Phase 6, needs approval).

The UHD 750 (32 execution units, shared memory) is not assumed to be faster
than eight AVX-512 cores. The benchmark measures both, in FP16 and FP32.

## 4. Licences

Checked on 2026-12-21. "Read" means the licence file in the upstream repository
was opened; "statement" means a sentence in the upstream README; "not checked"
means the licence is quoted from memory and still has to be confirmed.

| Model | Terms | How checked |
|---|---|---|
| yunet | MIT | read |
| sface | Apache-2.0 | read |
| mp_face_landmarks | Apache-2.0 (MediaPipe model card) | not checked |
| ghost_1_256 | Apache-2.0 for GHOST (ai-forever/ghost); this ONNX conversion is hosted by FaceFusion and takes its identity vector from ArcFace | read (GHOST repository) |
| simswap_256 | CC BY-NC 4.0, non-commercial | read |
| inswapper_128, scrfd_2.5g, arcface_w600k_r50 | InsightFace: non-commercial research only. The official inswapper repository on Hugging Face was disabled at the author's request because the weights carry no redistribution licence. | statement |
| hyperswap_1a_256 | no licence file with the weights; FaceFusion's code is OpenRAIL-AS | read (no licence found) |
| hififace_unofficial_256, uniface_256, LivePortrait ONNX, 2dfan4 | no licence published with these files | not checked |

Consequences:

- Only yunet, sface and mp_face_landmarks are downloaded by default. Every face
  model needs `--accept-restricted`, which is your statement that the use is
  personal and non-commercial.
- **No face-swap model with pretrained weights has a clean permissive licence
  end to end**, because all of them take the identity vector from an ArcFace
  model trained on research-only data. For a private game between consenting
  friends this is a tolerable position for the non-commercial models; it would
  not be for anything commercial or public. ghost_1_256 has the most permissive
  terms of the usable candidates.
- "Research only" is narrower than "non-commercial". Whether a private game
  counts is your decision; the benchmark runs without those models if you
  prefer (drop inswapper_128 with `-Models`).

## 5. How the final choice is made

`facefx.bench` runs each model on each backend the laptop offers (OpenVINO CPU,
OpenVINO GPU FP16 and FP32, ONNX Runtime CPU, ONNX Runtime DirectML), then
`facefx.bench.select` applies fixed rules:

1. Best backend per model: lowest P95 latency.
2. Frame time: fastest detector + face model + compositing, then measured for
   the top three face models by the pipeline benchmark.
3. Among face models inside the frame budget (50 ms for 20 FPS), the one with
   the highest quality prior wins; if none fits, the fastest is reported and
   the target is marked as not met.

Quality priors (hyperswap 90, inswapper 70, simswap 65, ghost 60, hififace 55,
uniface 50) are a provisional ranking from each model's published behaviour.
They are not measured by this project; Phase 4 confirms them by eye on your
two faces before anything is fixed.

## 6. Personalisation options (Phase 6, nothing started)

| Technique | Lowers compute? | Improves this pair's quality? | Cost |
|---|---|---|---|
| INT8 quantisation (NNCF) | Latency yes (2 to 4 times on this CPU); MACs unchanged | slight loss | calibration run on the laptop, no training |
| FP16 weights | CPU no; GPU already runs FP16; halves file size and memory | no change | none |
| Transfer learning / fine-tuning | **no**, same network | yes | GPU hours |
| Structured (channel) pruning + fine-tuning | yes, in proportion to removed channels | small loss | GPU hours to days |
| Unstructured pruning | **no** on this hardware (dense kernels do not get faster) | loss | not worth doing |
| Knowledge distillation into a small student for one identity pair | **yes**, the student is designed to a budget | close to the teacher for this pair only | training data from the teacher (hours of your own webcam footage), then GPU hours to days |
| Person-specific autoencoder from scratch | yes | highest for the pair | days on a strong GPU |

Training is not started without a measured feasibility check and your approval.
Training on the UHD 750 itself is not realistic; a distillation run would need
a rented or borrowed GPU, with the footage of both people handled under their
consent.
