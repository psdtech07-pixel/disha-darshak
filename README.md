# AprilTag Gantry Localization

AprilTag-based overhead localization for a 700 × 300 mm gantry workspace,
with a PySide6 live camera interface, offline video replay, and a warehouse
digital-twin simulation.

## Features

- Detects AprilTag 36h11 reference tags 0–11 and tagged objects 20–39.
- Estimates object position and heading from the calibrated planar homography.
- Offers optional untagged-object detection, a rectified view, and CSV export.
- Discovers cameras on Linux and Windows, with a 1280 × 960 MJPG capture target.
- Replays local video files through the same vision pipeline as a live camera.
- Runs the synthetic warehouse simulation using the shared localization code.
- Includes ESP32 stepper-controller firmware and the printable board template.

## Requirements

- Python 3.10 or later
- Packages listed in [`requirements.txt`](requirements.txt)
- A camera for live tracking, or a local video file for a demo

OpenCV's contrib build is used for AprilTag generation in the simulation. Keep
only one OpenCV Python distribution installed in a virtual environment.

## Install

### Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
./start.sh
```

### Windows 11 (PowerShell)

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
.\start.ps1
```

The launch scripts prefer the repository's `.venv`; otherwise they use Python
available on `PATH`. To choose another interpreter in Bash, set `PYTHON`.

## Run

Launch the live tracker:

```bash
./start.sh
```

Launch directly with a prerecorded feed:

```bash
python gantry_app.py --video path/to/demo_feed.mp4
```

The GUI's **Load Video File** button can also open a clip. Playback loops at the
clip's reported frame rate. Select a camera from the source dropdown; use
**Refresh Cameras** after plugging in a webcam. On Windows, camera names may
not be available through OpenCV, so entries are displayed by camera index.

Launch the warehouse simulation:

```bash
./start_simulation.sh
```

On Windows, use `.\start_simulation.ps1`. The simulation renders its own
overhead frames and sends them through the shared vision-localization helpers.

## Calibration and hardware

Print [`docs/assets/board_template_A1.pdf`](docs/assets/board_template_A1.pdf)
at 100% scale; do not use "fit to page". See
[`docs/hardware-and-calibration.md`](docs/hardware-and-calibration.md) for
board placement and firmware notes.

## Repository layout

```text
gantry_app.py                 Live tracker and shared vision pipeline
simulation/simulation.py      Warehouse digital twin
firmware/esp32_gantry/        ESP32 stepper-controller firmware
docs/                         Setup and calibration documentation
archive/                      Superseded tracker versions
.github/                      Issue templates and CI
```

Runtime CSV logs, local editor configuration, and workspace notes are
intentionally excluded from version control.

## Contributing and security

See [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`SECURITY.md`](SECURITY.md).
This repository currently has no license grant; contact the repository owner
before reusing or redistributing its contents.
