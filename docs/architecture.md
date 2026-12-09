# Architecture

`gantry_app.py` owns camera discovery, live and prerecorded frame acquisition,
AprilTag detection, homography calibration, object localization, tracking,
display overlays, and CSV export. Camera and video frames use the same
processing path after acquisition.

`simulation/simulation.py` renders synthetic overhead frames and reuses the
tracker's shared localization helpers through `VisionCore`. Keep the shared
homography and localization interfaces compatible when changing the tracker.

The current tag family is `tag36h11`: reference IDs 0–11 and object IDs 20–39.
The calibrated workspace is 700 × 300 mm. Untagged object detection is
optional and uses the same resolved board coordinates as tagged objects.

`archive/` contains superseded implementations for historical reference; use
the root tracker and simulator for current work.
