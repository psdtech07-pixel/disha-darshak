# Disha Darshak — Vision-Based Warehouse Localization & Digital Twin

**VIT Pune**

**Project team:** Kapil Savargaonkar, Parth Sadanand Debadwar, Abhiram Purandare

Disha Darshak combines an AprilTag 36h11 localization proof-of-concept with
interactive warehouse digital twins. The tabletop testbed maps a **700 ×
300 mm** board from overhead camera images; the warehouse simulations extend
the same localization concepts to rack storage, rover routing, camera coverage,
and order fulfillment.

## Project highlights

- Detects reference AprilTags **0–11** and tagged objects **20–39**; estimates
  position and heading from planar homography.
- Offers raw and rectified camera views, optional untagged-object detection,
  live USB camera selection, and CSV telemetry.
- Provides a 9-rack localization digital twin with planned routes, rover
  breadcrumbs, and a live physical-camera AR view.
- Includes a standalone **Shriram Namkeen** commercial warehouse simulation:
  **16 racks**, four overhead cameras, camera handoffs, intrusion/obstruction
  simulation, order fulfillment, and an itemized Rupee BOM.
- Reported evaluation highlights: **0.90–1.45 mm RMSE** and **18.4 ms CPU
  frame latency**. Results depend on camera, board setup, and test conditions.

## Repository structure

```text
main.py                              AprilTag localization application
disha_darshak/
  app.py                             Main Qt UI, camera views, and overlays
  camera.py                          Camera discovery and frame normalization
  localization.py                   Homography, pose, and object tracking
archive/v1/gantry_app.py             Legacy serial gantry interface
simulation/
  simulation.py                      9-rack digital twin and live-camera AR
  shriram_warehouse_sim.py           Standalone 16-rack, 4-camera simulator
docs/assets/board_template_A1.pdf    Printable 1:1 calibration-board template
archive/v1/board_template_A1.pdf     Previous calibration-board template
scripts/                             Install and application launchers
start_shriram_sim.sh                 Shriram warehouse launcher
requirements.txt                     Python dependencies
```

Print the current board template at **100% / actual size**; disable “fit to
page” or any other scaling. Verify its dimensions before camera calibration.

## Installation

Requires Python 3.10 or later and `uv`.

### Linux / macOS

```bash
uv venv
source .venv/bin/activate
uv pip install --upgrade pip
uv pip install -r requirements.txt
```

### Windows PowerShell

```powershell
uv venv
.\.venv\Scripts\Activate.ps1
uv pip install --upgrade pip
uv pip install -r requirements.txt
```

The project uses `opencv-contrib-python` rather than installing both OpenCV
wheel variants: it provides the OpenCV-Python API and the `cv2.aruco` AprilTag
generation support used by the simulations.

## Run a mode

From the repository root:

| Mode | Command |
| --- | --- |
| Localization application | `uv run python main.py` |
| Replay a recorded video | `uv run python main.py --video path/to/video.mp4` |
| Legacy serial gantry interface | `uv run python archive/v1/gantry_app.py` |
| 9-rack localization digital twin | `./scripts/start_simulation.sh` |
| Shriram Namkeen 16-rack simulation | `./start_shriram_sim.sh` |

On Windows, run `.\scripts\start.ps1` for the main application or
`.\scripts\start_simulation.ps1` for the 9-rack simulator. Run the Shriram
simulator on any platform with `uv run python simulation/shriram_warehouse_sim.py`.

The 9-rack simulator includes a live USB camera option with raw and rectified
views. Select the intended camera from the camera menu; no internal camera is
opened implicitly. The Shriram simulator provides a stitched warehouse map,
four rectified camera views, and a 2×2 CCTV view.

## Hardware and calibration

The tabletop testbed uses a 700 × 300 mm AprilTag 36h11 board and an overhead
camera. See [hardware and calibration](docs/hardware-and-calibration.md) for
camera setup and placement guidance. Use the printable board above for
repeatable measurements.

The archived gantry interface can communicate with a serial controller; its
hardware controls are separate from the camera-only digital-twin modes.

Runtime detection logs, telemetry CSVs, Python caches, and local environments
are ignored by Git.
