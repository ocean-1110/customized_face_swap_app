# Troubleshooting (phases 1 and 2)

## Installation

**"No supported Python found"**
Install 64-bit Python 3.12 (`winget install Python.Python.3.12`), open a new
terminal, run `install.bat` again. Python 3.11 and 3.13 also work; 3.12 is the
tested version.

**"running scripts is disabled on this system"**
Use `install.bat` / `benchmark.bat`, or start the script with
`powershell -ExecutionPolicy Bypass -File scripts\install.ps1`.

**`ImportError: DLL load failed` for openvino or onnxruntime**
Install the Microsoft Visual C++ 2015-2022 Redistributable (x64):
`winget install Microsoft.VCRedist.2015+.x64`.

**pip installs both `onnxruntime` and `onnxruntime-directml`**
They overwrite each other. In the project folder run
`.venv\Scripts\python.exe -m pip uninstall -y onnxruntime onnxruntime-directml`
and then `install.bat`.

## Hardware check

**`Target : NO` on the laptop**
The lines below it say what differs. If the laptop really is the i7-11700 /
UHD 750 machine and only a name is written differently, correct the matching
value in `config\target_hardware.toml`.

**OpenVINO lists only `CPU`, no `GPU`**
The Intel graphics driver is missing, too old, or the laptop is running on the
Microsoft Basic Display Adapter. Install the current Intel graphics driver
from Intel or the laptop maker, reboot, run `install.bat` again. The benchmark
still works without it and reports CPU backends only.

**ONNX Runtime does not list `DmlExecutionProvider`**
The plain `onnxruntime` package is installed instead of `onnxruntime-directml`;
see above.

## Benchmark

**A backend shows "Did not run"**
The report prints the error. Usual causes:
- `DirectML did not initialise`: no DirectX 12 driver for the adapter.
- `ONNX Runtime cannot load .tflite files`: expected for `mp_face_landmarks`;
  that model is benchmarked on OpenVINO only.
- `timed out`: the model needs more than 10 minutes on that backend; it is far
  too slow to be a candidate. Raise the limit with `--timeout` only if curious.
- An OpenVINO GPU error on one model while others work: that model uses an
  operation the GPU plugin does not support at the current driver level.

**"Warning: other programs were using N % of the CPU"**
Close browsers, updaters and video calls, then run again. Numbers measured
under load are not used for decisions.

**Results change from run to run**
Use mains power and the Windows "Best performance" power mode, wait for the
fans to settle, and do not use `-Quick`. Compare the median, which is the most
stable figure.

**GPU % and GPU memory show `n/a`**
Windows has no GPU performance counters for this adapter (basic display
driver, or a remote-desktop session). Latency figures are unaffected.

**The first OpenVINO GPU run of a model is very slow to load**
The GPU plugin compiles the model on first use and stores the result in
`.ov_cache`. Later loads are fast. Delete `.ov_cache` after a driver update.

**Download fails or reports a wrong size / SHA-256**
The file was cut off or changed upstream. Run
`.venv\Scripts\python.exe -m facefx.models.download --models <key> --force --accept-restricted`.
A repeated SHA-256 mismatch means the published file is no longer the one that
was evaluated: do not use it.

**Not enough memory**
A large face model needs more than 1 GB of RAM during a CPU run. Close other
programs, or benchmark fewer models with `-Models`.

## Removing everything

Delete the project folder. The virtual environment, models, caches and reports
are all inside it; nothing is installed elsewhere.
