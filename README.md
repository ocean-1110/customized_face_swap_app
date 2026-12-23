# facefx

A local Windows application that applies a facial identity effect to your
webcam picture, using one reference person who has agreed to it. It is built
for a private game between consenting friends: everything runs on your own
computer, and the output always carries a visible "AI-modified" mark.

Target computer: Windows 11, Intel Core i7-11700, Intel UHD Graphics 750,
32 GB RAM. No NVIDIA GPU is needed or used.

## Status

| Phase | Content | State |
|---|---|---|
| 1 | Environment setup, hardware detection | done |
| 2 | Model evaluation, inference benchmark | tooling done; **needs one run on the laptop** |
| 3 | Webcam capture and face tracking | not started |
| 4 | Face effect inference and preview | not started |
| 5 | Performance optimisation (INT8, async pipeline) | not started |
| 6 | Optional personalisation | not started, needs approval |
| 7 | Tests, documentation, packaging | tests and docs exist for phases 1 and 2 |

The project is developed on one computer and used on another. Phases 3 to 7
depend on which model and backend are fast enough on the laptop, so they start
after the laptop's benchmark report exists.

## Run the benchmark on the laptop

1. Copy this folder to the laptop. Leave out `.venv`. Copying `models` saves a
   3.2 GB download.
2. Install Python 3.12 (64-bit) if it is missing: `winget install Python.Python.3.12`
3. Double-click `install.bat`. It creates `.venv` inside this folder, installs
   the pinned packages there and prints what it detected. The last line must
   say `Target : YES`.
4. Close other programs, plug in the charger, then double-click `benchmark.bat`.
   Expect about an hour.
5. Send back `reports\benchmark_report.md` and `reports\benchmark_latest.json`.

`benchmark.bat` downloads face models whose licences are non-commercial,
research-only or unpublished. Read section 4 of
[docs/model-selection.md](docs/model-selection.md) first. To benchmark only
chosen models:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\benchmark.ps1 -AcceptRestricted -Models yunet,mp_face_landmarks,sface,ghost_1_256,hyperswap_1a_256
```

Useful options: `-Quick` (shorter runs), `-Camera 0` (adds a pipeline run on
real webcam frames), `-Backends ov-cpu,ov-gpu`.

## What the benchmark measures

For every model on every backend the computer offers (OpenVINO CPU, OpenVINO
GPU in FP16 and FP32, ONNX Runtime CPU, ONNX Runtime DirectML):

- mean, median and P95 latency, and frames per second;
- CPU use, GPU use, RAM and GPU memory of the benchmark process;
- model load time.

Then, for the three most promising face models, the full per-frame pipeline
(resize, detect, align, face model, composite, colour conversion) with a
breakdown per stage. Each measurement runs in its own process with warm-up
runs and identical seeded inputs. The fastest backend is chosen from the
numbers; the GPU is never assumed to be faster.

The report states whether it was produced on the target laptop. A report from
any other machine is marked NON-TARGET and is not used for selection.

## Commands

Run from the project folder with `.venv\Scripts\python.exe`:

| Command | Purpose |
|---|---|
| `-m facefx.hardware` | detect CPU, GPU, runtimes; compare with the target |
| `-m facefx.models.download --list` | show candidate models, sizes, licences |
| `-m facefx.models.download --accept-restricted` | download all candidates |
| `-m facefx.models.complexity` | parameters and MACs of each model |
| `-m facefx.bench` | full benchmark, report and selection |
| `-m pytest` | automated tests (after `install.ps1 -Dev`) |

## Layout

```
config/target_hardware.toml   the laptop's specification, used to label reports
src/facefx/hardware.py        Phase 1: hardware and runtime detection
src/facefx/backends.py        one session interface over OpenVINO and ONNX Runtime
src/facefx/models/            catalog (URLs, checksums, licences), download, complexity
src/facefx/bench/             worker, pipeline timing, monitor, selection, report
scripts/                      install.ps1, benchmark.ps1
tests/                        pytest suite
docs/                         model selection report, troubleshooting
models/, reports/             downloaded weights and generated reports (not in git)
```

## Privacy and consent

- Nothing is uploaded. The only network use is downloading model files.
- The benchmark uses synthetic frames and random tensors. It needs no photo of
  anyone. `-Camera` reads webcam frames into memory only and saves none.
- Use a reference image only of a person who has agreed. Reference images and
  identity data will live in `data/` (never committed); deleting that folder
  removes them. The application phases add a delete button for this.

## More

- [docs/model-selection.md](docs/model-selection.md): candidates, measured
  complexity, licences, selection rules, personalisation options.
- [docs/troubleshooting.md](docs/troubleshooting.md)
