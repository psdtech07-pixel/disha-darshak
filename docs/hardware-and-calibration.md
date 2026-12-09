# Hardware and calibration

## Reference board

The tracker uses a 700 × 300 mm planar workspace and AprilTag 36h11 reference
tags 0–11. Print [`assets/board_template_A1.pdf`](assets/board_template_A1.pdf)
at 100% scale and verify the printed dimensions before calibrating. Keep the
board flat and the camera fixed above it. Avoid glare and ensure the reference
tags remain visible to the camera.

The GUI requests 1280 × 960 MJPG for cameras where the driver supports it.
The tracker converts captured frames to grayscale in Python before AprilTag
detection. Select a detected source in the camera dropdown, or use **Refresh
Cameras** after connecting a device. On Windows, OpenCV may expose indices
without descriptive device names.

For a demo without a camera, start `gantry_app.py --video path/to/clip.mp4` or
use **Load Video File**. Use footage showing the same board geometry and tag
layout as the configured calibration.

## ESP32 stepper firmware

The source is in `firmware/esp32_gantry/esp32_gantry.ino`. The firmware uses
GPIO 12 for direction, GPIO 14 for step, and serial at 115200 baud. Confirm
that these pins match the connected driver and controller before powering
hardware.

Supported newline-terminated serial commands:

- `PING` — return the current step position.
- `ZERO` — set the reported position to zero when idle.
- `MOVE <signed_steps> <step_interval_us>` — move with a bounded step interval.
- `STOP` — stop an active move.

The firmware is a separate component; the vision application does not
automatically drive hardware.
