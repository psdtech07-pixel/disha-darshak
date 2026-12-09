# Architecture

`main.py` starts the PySide6 application in `disha_darshak.app`. Camera
discovery, video replay, and frame normalization live in
`disha_darshak.camera`; AprilTag detection, homography calibration, object
localization, and tracking live in `disha_darshak.localization`. The GUI owns
display overlays and CSV export. Live and prerecorded frames use the same
processing path after acquisition.

`simulation/simulation.py` renders synthetic overhead frames and reuses the
shared localization mixin through `VisionCore`. Keep the shared homography
and pose interfaces compatible when changing the tracker.

The current tag family is `tag36h11`: reference IDs 0–11 and object IDs 20–39.
The calibrated workspace is 700 × 300 mm. Untagged object detection is
optional and uses the same resolved board coordinates as tagged objects.

`archive/` contains superseded implementations for historical reference.
