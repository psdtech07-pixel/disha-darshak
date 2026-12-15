# Disha Darshak

Disha Darshak is a camera-based AprilTag localization application for a
700 × 300 mm tabletop workspace, with offline video replay and a warehouse
digital-twin simulation.

## One-Line Quick Install

### Linux / macOS

```bash
curl -fsSL https://raw.githubusercontent.com/psdtech07-pixel/disha-darshak/main/scripts/install.sh | bash
```

### Windows PowerShell

```powershell
irm https://raw.githubusercontent.com/psdtech07-pixel/disha-darshak/main/scripts/install.ps1 | iex
```

## Features

- Detects AprilTag 36h11 reference tags 0–11 and tagged objects 20–39.
- Estimates object position and heading from planar homography calibration.
- Offers optional untagged-object detection, a rectified view, and CSV export.
- Discovers webcams on Linux and Windows and requests 1280 × 960 MJPG capture.
- Processes prerecorded clips through the same localization pipeline as a
  live camera.
- Runs the synthetic warehouse simulation on shared localization code.
- Includes a printable calibration board.

## Requirements

- Python 3.10 or later
- Packages listed in [`requirements.txt`](requirements.txt)
- A webcam, or a prerecorded video for a demo

The simulation uses OpenCV's contrib modules for AprilTag marker generation.
Install only one OpenCV Python distribution in your virtual environment.

## Quick start

### Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
./scripts/start.sh
```

### Windows 11 (PowerShell)

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
.\scripts\start.ps1
```

The launch scripts prefer the repository's `.venv`; otherwise they use Python
available on `PATH`. To choose another interpreter in Bash, set `PYTHON`.

## Run the application

Launch with a camera:

```bash
python main.py
```

Launch with a prerecorded video:

```bash
python main.py --video path/to/demo.mp4
```

The **Load Video File** button opens a clip in the GUI. Replay loops at the
clip's reported frame rate. Select a camera from the source dropdown and use
**Refresh Cameras** after plugging in a webcam. On Windows, camera entries may
be shown by index if the driver does not provide names.

## Run the simulation

```bash
./scripts/start_simulation.sh
```

On Windows, run `.\scripts\start_simulation.ps1`. The simulation renders
synthetic overhead frames and uses the same localization module.

Launch the standalone Shriram Namkeen commercial warehouse demonstration on
Linux/macOS with:

```bash
./start_shriram_sim.sh
```

It includes a 16-rack inventory, multi-camera AprilTag views, autonomous order
fulfillment, aisle obstruction simulation, and dispatch BOM export.

## Calibration and hardware

Print [`docs/assets/board_template_A1.pdf`](docs/assets/board_template_A1.pdf)
at 100% scale; do not use "fit to page". See
[`docs/hardware-and-calibration.md`](docs/hardware-and-calibration.md) for
board placement and camera calibration details.

## Project structure

```text
main.py                              Application entry point
disha_darshak/
  __init__.py                        Package entry
  app.py                             Main GUI and overlays
  camera.py                          Camera/video input and frame normalization
  localization.py                   AprilTag detection and pose estimation
simulation/simulation.py             Warehouse digital twin
scripts/                              Linux and Windows launchers
docs/                                 Setup and calibration documentation
archive/                              Superseded tracker implementations
.github/                              Issue templates and CI
```

Runtime CSV logs, local editor configuration, and workspace notes are excluded
from version control.
