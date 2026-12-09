#!/usr/bin/env bash
set -e

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VENV_PYTHON="$HOME/.global_env/bin/python"
CAM_DEV="/dev/video2"

echo "=== Disha Darshak — AprilTag Gantry Startup ==="

if [ ! -x "$VENV_PYTHON" ]; then
    echo "[ERROR] Python environment not found or not executable: $VENV_PYTHON" >&2
    exit 1
fi

# 1. Verify Lenovo FHD Webcam (/dev/video2) and lock continuous autofocus if supported
if [ -e "$CAM_DEV" ]; then
    echo "[OK] Found Lenovo webcam at $CAM_DEV"
    v4l2-ctl -d "$CAM_DEV" -c focus_automatic_continuous=0 2>/dev/null || true
else
    echo "[WARN] $CAM_DEV not found! Check USB connection."
fi

# 2. Check ESP32 Serial connection
ESP_PORT=$(ls /dev/ttyUSB* /dev/ttyACM* 2>/dev/null | head -n 1 || true)
if [ -n "$ESP_PORT" ]; then
    echo "[OK] Found ESP32 serial port at $ESP_PORT"
    # Ensure user has read/write access (or remind if dialout/uucp permissions are needed)
    if [ ! -w "$ESP_PORT" ]; then
        echo "[WARN] No write permission on $ESP_PORT. Add your user to the appropriate serial-access group, then log in again."
    fi
else
    echo "[WARN] No ESP32 detected on /dev/ttyUSB* or /dev/ttyACM*."
fi

# 3. Launch the AprilTag Gantry GUI App
cd "$PROJECT_DIR"
echo "[RUN] Launching gantry_app.py..."
exec "$VENV_PYTHON" "$PROJECT_DIR/gantry_app.py"
