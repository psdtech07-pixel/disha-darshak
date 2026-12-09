import math
import platform
from pathlib import Path

import cv2


CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 960
CAMERA_EXPOSURE = 300
NO_CAMERA_MESSAGE = (
    "No camera detected — connect USB webcam and click Refresh, "
    "or click Load Video File"
)


def frame_to_grayscale(frame):
    if len(frame.shape) == 3:
        if frame.shape[2] == 4:
            return cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
        if frame.shape[2] == 1:
            return frame[:, :, 0]
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return frame


def normalize_frame(frame):
    gray = frame_to_grayscale(frame)
    if len(frame.shape) == 2 or frame.shape[2] == 1:
        frame_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    elif frame.shape[2] == 4:
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    else:
        frame_bgr = frame
    return frame_bgr, gray


def _camera_backends():
    system = platform.system()
    if system == "Linux":
        return [cv2.CAP_V4L2]
    if system == "Windows":
        return [cv2.CAP_DSHOW, cv2.CAP_MSMF]
    return [cv2.CAP_ANY]


def _configure_camera(capture):
    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    capture.set(cv2.CAP_PROP_CONVERT_RGB, 1)


def _open_camera(source, backend):
    try:
        capture = cv2.VideoCapture(source, backend)
    except cv2.error:
        return None
    if not capture.isOpened():
        capture.release()
        return None
    _configure_camera(capture)
    return capture


def _camera_label(index):
    device = Path(f"/dev/video{index}")
    by_id = Path("/dev/v4l/by-id")
    if by_id.exists():
        for alias in sorted(by_id.glob("*-video-index0")):
            if alias.resolve() == device:
                name = alias.name.rsplit("-video-index0", 1)[0]
                return f"{name} (index {index})"
    return f"Camera index {index}"


def _is_external_linux_camera(index):
    device_path = Path("/sys/class/video4linux") / f"video{index}" / "device"
    return device_path.exists() and "usb" in str(device_path.resolve()).casefold()


def discover_camera_sources():
    system = platform.system()
    devices = []

    def add_if_available(
        source, backend, label, external=False, require_frame=True
    ):
        capture = _open_camera(source, backend)
        if capture is None:
            return False
        available = True
        if require_frame:
            try:
                available = capture.read()[0]
            except cv2.error:
                available = False
        capture.release()
        if available:
            devices.append({
                "source": source,
                "backend": backend,
                "label": label,
                "external": external,
            })
            return True
        return False

    if system == "Linux":
        loopback = Path("/dev/video10")
        if loopback.exists():
            add_if_available(
                str(loopback),
                cv2.CAP_V4L2,
                "v4l2loopback (/dev/video10)",
                require_frame=False,
            )
        for index in range(6):
            external = _is_external_linux_camera(index)
            add_if_available(
                index, cv2.CAP_V4L2, _camera_label(index), external
            )
        if devices and devices[0]["source"] != "/dev/video10":
            devices.sort(key=lambda device: not device["external"])
    else:
        for index in range(6):
            for backend in _camera_backends():
                if add_if_available(
                    index,
                    backend,
                    f"Camera index {index}",
                ):
                    break
    return devices


def get_camera_source(source=None):
    if source is None:
        for device in discover_camera_sources():
            capture = _open_camera(device["source"], device["backend"])
            if capture is not None:
                return capture
        return None
    if isinstance(source, dict):
        return _open_camera(source["source"], source["backend"])
    for backend in _camera_backends():
        capture = _open_camera(source, backend)
        if capture is not None:
            return capture
    return None


def open_video_file(path):
    try:
        capture = cv2.VideoCapture(str(path))
    except cv2.error:
        return None
    if not capture.isOpened():
        capture.release()
        return None
    return capture


def read_frame(capture, loop_video=False):
    try:
        ret, frame = capture.read()
    except cv2.error:
        ret, frame = False, None
    if (not ret or frame is None) and loop_video:
        try:
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = capture.read()
        except cv2.error:
            ret, frame = False, None
    return ret, frame


def video_frame_interval_ms(capture):
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps <= 0:
        fps = 30.0
    return max(1, round(1000 / fps))
