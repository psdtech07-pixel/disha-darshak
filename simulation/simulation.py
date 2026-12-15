import csv
import heapq
import sys
import time
from functools import lru_cache
from itertools import permutations
from pathlib import Path
from typing import cast

import cv2
import numpy as np

from PySide6.QtCore import Qt, QTimer, QRectF, QPointF
from PySide6.QtGui import (
    QColor,
    QFont,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from disha_darshak import camera, localization


FRAME_WIDTH = 1280
FRAME_HEIGHT = 960
BOARD_WIDTH_MM = 700.0
BOARD_HEIGHT_MM = 300.0
ANCHOR_TAG_MM = 50.0
ANCHOR_PATCH_MM = 62.5
ROVER_TAG_MM = 28.0
ROVER_PATCH_MM = 35.0
ROVER_BODY_MM = 38.0
ROVER_FOV_RADIUS_MM = 45.0
HORIZONTAL_AISLES_Y = (54.0, 114.0, 184.0, 248.0)
VERTICAL_AISLES_X = (45.0, 242.0, 447.0, 655.0)
RACK_BAY_X = (140.0, 345.0, 550.0)
ORIGIN = (45.0, 54.0)
AISLE_SNAP_TOLERANCE_MM = 2.0
PIXELS_PER_MM = 1.62
HEADING_TOLERANCE_DEG = 2.5
BOARD_LEFT = (FRAME_WIDTH - BOARD_WIDTH_MM * PIXELS_PER_MM) / 2.0
BOARD_TOP = (FRAME_HEIGHT - BOARD_HEIGHT_MM * PIXELS_PER_MM) / 2.0
ANCHORS_MM = {
    tag_id: (float(x), y)
    for y, start_id, anchor_x in (
        (30.0, 0, (100.0, 167.0, 289.0, 411.0, 533.0, 655.0)),
        (270.0, 6, (45.0, 167.0, 289.0, 411.0, 533.0, 655.0)),
    )
    for tag_id, x in zip(
        range(start_id, start_id + 6),
        anchor_x,
    )
}
LIGHT_BG = "#F1F5F9"
GRID_COLOR = "#DCE4EC"
INK = "#263548"
BLUE = "#2563EB"
GREEN = "#16A34A"
ORANGE = "#EA8A24"
PHYSICAL_CAMERA_ERROR = (
    "Physical USB Camera not detected or busy — close gantry_app.py or check /dev/video2"
)
PHYSICAL_CAMERA_SELECT_MESSAGE = (
    "Select a camera from the CAMERA menu. Use Refresh Cameras to rescan devices."
)
RACKS = [
    {
        "key": "RACK-A01", "name": "RACK-A01", "tag": "TAG-01", "sku": "Servo Motors (SKU-101)",
        "left": 75.0, "right": 205.0, "top": 66.0, "bottom": 82.0,
    },
    {
        "key": "RACK-A02", "name": "RACK-A02", "tag": "TAG-02", "sku": "LiDAR Modules (SKU-102)",
        "left": 280.0, "right": 410.0, "top": 66.0, "bottom": 82.0,
    },
    {
        "key": "RACK-A03", "name": "RACK-A03", "tag": "TAG-03", "sku": "ESP32 Controllers (SKU-103)",
        "left": 485.0, "right": 615.0, "top": 66.0, "bottom": 82.0,
    },
    {
        "key": "RACK-B01", "name": "RACK-B01", "tag": "TAG-04", "sku": "18650 Battery Packs (SKU-201)",
        "left": 75.0, "right": 205.0, "top": 141.5, "bottom": 156.5,
    },
    {
        "key": "RACK-B02", "name": "RACK-B02", "tag": "TAG-05", "sku": "Stepper Drivers (SKU-202)",
        "left": 280.0, "right": 410.0, "top": 141.5, "bottom": 156.5,
    },
    {
        "key": "RACK-B03", "name": "RACK-B03", "tag": "TAG-06", "sku": "Ultrasonic Sensors (SKU-203)",
        "left": 485.0, "right": 615.0, "top": 141.5, "bottom": 156.5,
    },
    {
        "key": "RACK-C01", "name": "RACK-C01", "tag": "TAG-07", "sku": "Aluminum Extrusions (SKU-301)",
        "left": 75.0, "right": 205.0, "top": 211.0, "bottom": 221.0,
    },
    {
        "key": "RACK-C02", "name": "RACK-C02", "tag": "TAG-08", "sku": "Optical Lenses (SKU-302)",
        "left": 280.0, "right": 410.0, "top": 211.0, "bottom": 221.0,
    },
    {
        "key": "RACK-C03", "name": "RACK-C03", "tag": "TAG-09", "sku": "AprilTag Labels (SKU-303)",
        "left": 485.0, "right": 615.0, "top": 211.0, "bottom": 221.0,
    },
]
for rack in RACKS:
    rack["x"] = (rack["left"] + rack["right"]) / 2.0
    rack["y"] = (rack["top"] + rack["bottom"]) / 2.0
    rack["target"] = False


def rack_by_key(key):
    return next(rack for rack in RACKS if rack["key"] == key)


def rack_bay(rack):
    row = rack["key"][5]
    aisle_y = {"A": 114.0, "B": 184.0, "C": 248.0}[row]
    return rack["x"], aisle_y
@lru_cache(maxsize=40)
def make_tag_texture(tag_id):
    aruco = getattr(cv2, "aruco", None)
    if aruco is None:
        raise RuntimeError(
            "OpenCV's aruco module is required for genuine AprilTag 36h11 textures"
        )
    try:
        dictionary = aruco.getPredefinedDictionary(aruco.DICT_APRILTAG_36h11)
        if hasattr(aruco, "generateImageMarker"):
            marker = aruco.generateImageMarker(dictionary, tag_id, 200)
        else:
            marker = aruco.drawMarker(dictionary, tag_id, 200)
    except (AttributeError, cv2.error) as exc:
        raise RuntimeError(f"Unable to generate AprilTag 36h11 ID {tag_id}") from exc
    quiet = 25
    return cv2.copyMakeBorder(
        marker, quiet, quiet, quiet, quiet, cv2.BORDER_CONSTANT, value=255
    )


@lru_cache(maxsize=13)
def make_tag_qimage(tag_id):
    tag = make_tag_texture(tag_id)
    if tag_id == 20:
        tag = np.rot90(tag, 2).copy()
    rgba = cv2.cvtColor(tag, cv2.COLOR_GRAY2RGBA)
    return QImage(
        rgba.data,
        rgba.shape[1],
        rgba.shape[0],
        rgba.strides[0],
        QImage.Format.Format_RGBA8888,
    ).copy()


class VisionCore(localization.LocalizationMixin):
    """Runs the existing tracker pipeline against the simulation's rendered frame."""

    def __init__(self):
        self.initialize_localization()
        self.detect_untagged_enabled = False
        self.shadow_cutoff_slider = _SimpleValue(30)
        self.spin_min_area = _SimpleValue(150.0)
        self.spin_max_area = _SimpleValue(localization.OBJECT_MAX_AREA_MM2)

    @staticmethod
    def anchor_center_transform(anchors):
        if len(anchors) < 4:
            return None
        image_centers = np.asarray(
            [anchor.center for anchor in anchors], dtype=np.float32
        )
        board_centers = np.asarray(
            [ANCHORS_MM[anchor.tag_id] for anchor in anchors], dtype=np.float32
        )
        transform, _ = cv2.findHomography(image_centers, board_centers)
        return transform

    @staticmethod
    def anchor_correspondences(anchors, center_transform=None):
        image_points = []
        board_points = []
        half = ANCHOR_TAG_MM / 2.0
        corner_offsets = ((-half, half), (half, half), (half, -half), (-half, -half))
        if center_transform is None:
            center_transform = VisionCore.anchor_center_transform(anchors)
        for anchor in anchors:
            cx, cy = ANCHORS_MM[anchor.tag_id]
            targets = np.asarray(
                [(cx + dx, cy + dy) for dx, dy in corner_offsets],
                dtype=np.float32,
            )
            corners = np.asarray(anchor.corners, dtype=np.float32)
            if center_transform is None:
                ordered = localization.LocalizationMixin.tag_corners_in_canonical_order(
                    anchor
                )
            else:
                projected = localization.LocalizationMixin.transform_points(
                    corners, center_transform
                )
                costs = np.linalg.norm(
                    projected[:, None, :] - targets[None, :, :], axis=2
                )
                order = min(
                    permutations(range(4)),
                    key=lambda candidate: sum(
                        costs[index, target_index]
                        for index, target_index in enumerate(candidate)
                    ),
                )
                ordered = np.empty_like(corners)
                for index, target_index in enumerate(order):
                    ordered[target_index] = corners[index]
            image_points.extend(ordered)
            board_points.extend(targets)
        return (
            np.asarray(image_points, dtype=np.float32),
            np.asarray(board_points, dtype=np.float32),
        )

    def resolve_homography(self, anchors):
        transform, local_anchors, center_transform, mode, error = (
            super().resolve_homography(anchors)
        )
        if (
            transform is not None
            and {anchor.tag_id for anchor in anchors}
            == set(localization.BOARD_ANCHORS_MM)
        ):
            self.locked_homography = transform
            self.locked_anchors = list(local_anchors)
            self.locked_anchor_centers = {
                anchor.tag_id: np.asarray(anchor.center, dtype=np.float32).copy()
                for anchor in local_anchors
            }
            self.locked_center_transform = center_transform
            self.locked_reprojection_error = error
            mode = "LOCKED"
        elif self.locked_homography is not None:
            mode = "LOCKED"
        return transform, local_anchors, center_transform, mode, error

    def localize(self, frame):
        gray = camera.frame_to_grayscale(frame)
        detections = self.detect_tags(gray)
        anchors = sorted(
            [
                detection
                for detection in detections
                if detection.tag_id in ANCHORS_MM
            ],
            key=lambda detection: detection.tag_id,
        )
        transform, local_anchors, center_transform, mode, error = (
            self.resolve_homography(anchors)
        )
        cache = (
            self.locked_local_homographies
            if self.locked_homography is not None
            else {}
        )
        rover = None
        for detection in detections:
            if detection.tag_id != 20 or transform is None:
                continue
            local = self.local_homography(
                detection.center, local_anchors, center_transform, cache
            )
            if local is None:
                continue
            pose = self.estimate_tag_pose(detection, local)
            if pose is None:
                continue
            center = pose["center_mm"]
            angle = pose["angle_deg"]
            tag_state = self.tagged_track_states.setdefault(
                20, {"missed_frames": 0}
            )
            self.update_display_filter(
                tag_state,
                {
                    "x_mm": float(center[0]),
                    "y_mm": float(center[1]),
                    "angle_deg": angle,
                    "area_mm2": pose["area_mm2"],
                },
                360.0,
            )
            rover = {
                "x_mm": float(center[0]),
                "y_mm": float(center[1]),
                "angle_deg": angle,
            }
            break
        untagged = []
        if transform is not None and self.detect_untagged_enabled:
            found = self.detect_untagged_objects(
                gray,
                frame,
                transform,
                detections,
                local_anchors,
                center_transform,
                cache,
                self.shadow_cutoff_slider.value(),
                self.spin_min_area.value(),
                self.spin_max_area.value(),
            )
            untagged = self.update_untagged_tracks(found)
        return {
            "detections": detections,
            "anchors": anchors,
            "transform": transform,
            "mode": mode,
            "error": error,
            "rover": rover,
            "untagged": untagged,
        }


class PhysicalCameraVision(localization.LocalizationMixin):
    """Runs the same calibrated board pipeline as the main application."""

    def __init__(self):
        self.initialize_localization()
        self.background_frame = None
        self.shadow_cutoff_slider = _SimpleValue(30)
        self.spin_min_area = _SimpleValue(150.0)
        self.spin_max_area = _SimpleValue(localization.OBJECT_MAX_AREA_MM2)

    def reset(self):
        self.clear_homography_lock()
        self.transform_cache = None
        self.last_reprojection_error = None
        self.tagged_objects.clear()
        self.tagged_track_states.clear()
        self.untagged_tracks.clear()
        self.next_object_id = 1

    def capture_background(self, frame):
        frame, _ = camera.normalize_frame(frame)
        self.background_frame = frame.copy()
        self.untagged_tracks.clear()
        self.next_object_id = 1

    def clear_background(self):
        self.background_frame = None
        self.untagged_tracks.clear()
        self.next_object_id = 1

    def close(self):
        self.detector = None

    def process(self, frame):
        frame, gray = camera.normalize_frame(frame)
        detections = cast(list, self.detect_tags(gray))
        anchors = sorted(
            (
                detection for detection in detections
                if detection.tag_id in localization.BOARD_ANCHORS_MM
            ),
            key=lambda anchor: anchor.tag_id,
        )
        transform, local_anchors, center_transform, mode, error = (
            self.resolve_homography(anchors)
        )
        local_cache = (
            self.locked_local_homographies
            if self.locked_homography is not None
            else {}
        )

        current_tagged = {}
        tagged_detections = {}
        if transform is not None:
            for detection in detections:
                if detection.tag_id not in localization.TAGGED_OBJECT_IDS:
                    continue
                local_transform = self.local_homography(
                    detection.center,
                    local_anchors,
                    center_transform,
                    local_cache,
                )
                if local_transform is None:
                    continue
                pose = self.estimate_tag_pose(detection, local_transform)
                if pose is None:
                    continue
                track = self.tagged_track_states.setdefault(
                    detection.tag_id, {"missed_frames": 0}
                )
                track["missed_frames"] = 0
                stable = self.update_display_filter(
                    track,
                    {
                        "x_mm": float(pose["center_mm"][0]),
                        "y_mm": float(pose["center_mm"][1]),
                        "angle_deg": pose["angle_deg"],
                        "area_mm2": pose["area_mm2"],
                    },
                    360.0,
                )
                current_tagged[detection.tag_id] = {
                    "label": f"Tag #{detection.tag_id}",
                    "type": "Tagged",
                    **stable,
                }
                tagged_detections[detection.tag_id] = {
                    "detection": detection,
                    "pose": stable,
                }

        self.tagged_objects = current_tagged
        for tag_id in list(self.tagged_track_states):
            if tag_id not in current_tagged:
                track = self.tagged_track_states[tag_id]
                track["missed_frames"] += 1
                if track["missed_frames"] > localization.OBJECT_MAX_MISSED_FRAMES:
                    del self.tagged_track_states[tag_id]

        visible_untagged = []
        if transform is not None:
            segmentation_frame = frame
            segmentation_gray = gray
            if self.background_frame is not None:
                background = self.background_frame
                if background.shape[:2] != frame.shape[:2]:
                    background = cv2.resize(
                        background, (frame.shape[1], frame.shape[0])
                    )
                segmentation_frame = cv2.absdiff(frame, background)
                segmentation_gray = cv2.cvtColor(
                    segmentation_frame, cv2.COLOR_BGR2GRAY
                )
            untagged_detections = self.detect_untagged_objects(
                segmentation_gray,
                segmentation_frame,
                transform,
                detections,
                local_anchors,
                center_transform,
                local_cache,
                self.shadow_cutoff_slider.value(),
                self.spin_min_area.value(),
                self.spin_max_area.value(),
            )
            visible_untagged = self.update_untagged_tracks(untagged_detections)

        pose = current_tagged.get(20)
        if pose is None and current_tagged:
            pose = current_tagged[min(current_tagged)]
        if pose is None and visible_untagged:
            pose = visible_untagged[0][2]

        return {
            "detections": detections,
            "anchors": anchors,
            "transform": transform,
            "mode": mode,
            "error": error,
            "rover": pose,
            "tagged": current_tagged,
            "tagged_detections": tagged_detections,
            "untagged": visible_untagged,
        }


class _SimpleValue:
    def __init__(self, value):
        self._value = value

    def value(self):
        return self._value


def board_pixel(x_mm, y_mm):
    return BOARD_LEFT + x_mm * PIXELS_PER_MM, BOARD_TOP + y_mm * PIXELS_PER_MM


def paint_tag(frame, tag_id, x_mm, y_mm, patch_mm, heading=0.0):
    tag = make_tag_texture(tag_id)
    if tag_id == 20:
        tag = np.rot90(tag, 2).copy()
    size = max(1, round(patch_mm * PIXELS_PER_MM))
    patch = cv2.resize(tag, (size, size), interpolation=cv2.INTER_NEAREST)
    if heading:
        angle_radians = np.radians(heading)
        rotated_size = max(
            size,
            int(np.ceil(
                size * (abs(np.cos(angle_radians)) + abs(np.sin(angle_radians)))
            )),
        )
        center = ((size - 1) / 2.0, (size - 1) / 2.0)
        matrix = cv2.getRotationMatrix2D(center, -heading, 1.0)
        offset = (rotated_size - size) / 2.0
        matrix[0, 2] += offset
        matrix[1, 2] += offset
        patch = cv2.warpAffine(
            patch,
            matrix,
            (rotated_size, rotated_size),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=255,
        )
    cx, cy = board_pixel(x_mm, y_mm)
    left = round(cx - (patch.shape[1] - 1) / 2)
    top = round(cy - (patch.shape[0] - 1) / 2)
    frame[top:top + patch.shape[0], left:left + patch.shape[1]] = cv2.cvtColor(
        patch,
        cv2.COLOR_GRAY2BGR,
    )


def draw_carton_cv(frame, x_mm, y_mm):
    cx, cy = board_pixel(x_mm, y_mm)
    half_w = round(9 * PIXELS_PER_MM)
    half_h = round(7 * PIXELS_PER_MM)
    cv2.rectangle(
        frame,
        (round(cx) - half_w, round(cy) - half_h),
        (round(cx) + half_w, round(cy) + half_h),
        (112, 145, 183),
        -1,
    )
    cv2.line(
        frame,
        (round(cx), round(cy) - half_h),
        (round(cx), round(cy) + half_h),
        (72, 101, 135),
        2,
    )


def draw_rover_cv(frame, x_mm, y_mm, heading):
    center = np.asarray(board_pixel(x_mm, y_mm), dtype=np.float32)
    rotation = cv2.getRotationMatrix2D(
        (float(center[0]), float(center[1])), -heading, 1.0
    )
    body = np.asarray(
        [
            [-ROVER_BODY_MM / 2, -ROVER_BODY_MM / 2],
            [ROVER_BODY_MM / 2, -ROVER_BODY_MM / 2],
            [ROVER_BODY_MM / 2, ROVER_BODY_MM / 2],
            [-ROVER_BODY_MM / 2, ROVER_BODY_MM / 2],
        ],
        dtype=np.float32,
    )
    body_px = body * PIXELS_PER_MM + center
    body_px = cv2.transform(body_px.reshape(1, -1, 2), rotation)[0]
    cv2.fillConvexPoly(
        frame, np.rint(body_px).astype(np.int32), (220, 125, 55)
    )
    cv2.polylines(
        frame, [np.rint(body_px).astype(np.int32)], True, (145, 75, 30), 2
    )
    for wheel_x in (-13.0, 13.0):
        for wheel_y in (-13.0, 13.0):
            point = np.asarray(
                [[wheel_x, wheel_y]], dtype=np.float32
            ) * PIXELS_PER_MM + center
            point = cv2.transform(point.reshape(1, -1, 2), rotation)[0][0]
            cv2.rectangle(
                frame,
                (round(point[0] - 3), round(point[1] - 3)),
                (round(point[0] + 3), round(point[1] + 3)),
                (55, 62, 70),
                -1,
            )


def make_camera_background(obstacles, target_rack_key=None):
    frame = np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), (243, 245, 247), np.uint8)
    left = round(BOARD_LEFT)
    top = round(BOARD_TOP)
    right = round(BOARD_LEFT + BOARD_WIDTH_MM * PIXELS_PER_MM)
    bottom = round(BOARD_TOP + BOARD_HEIGHT_MM * PIXELS_PER_MM)
    cv2.rectangle(frame, (left, top), (right, bottom), (246, 246, 243), -1)
    cv2.rectangle(frame, (left, top), (right, bottom), (115, 129, 145), 2)
    for x in range(0, 701, 25):
        px, _ = board_pixel(x, 0)
        cv2.line(frame, (round(px), top), (round(px), bottom), (231, 235, 239), 1)
    for y in range(0, 301, 25):
        _, py = board_pixel(0, y)
        cv2.line(frame, (left, round(py)), (right, round(py)), (231, 235, 239), 1)
    for rack in RACKS:
        x1, y1 = board_pixel(rack["left"], rack["top"])
        x2, y2 = board_pixel(rack["right"], rack["bottom"])
        color = (
            (210, 252, 231)
            if rack["key"] == target_rack_key
            else (215, 224, 233)
        )
        cv2.rectangle(
            frame,
            (round(x1), round(y1)),
            (round(x2), round(y2)),
            color,
            -1,
        )
    for tag_id, (x, y) in ANCHORS_MM.items():
        paint_tag(frame, tag_id, x, y, ANCHOR_PATCH_MM)
    if obstacles:
        for x, y in ((270.5, 150.0), (476.0, 150.0)):
            draw_carton_cv(frame, x, y)
    return frame


def make_camera_frame(
    rover_x,
    rover_y,
    rover_heading,
    obstacles,
    background=None,
    target_rack_key=None,
):
    frame = (
        background.copy()
        if background is not None
        else make_camera_background(obstacles, target_rack_key)
    )
    draw_rover_cv(frame, rover_x, rover_y, rover_heading)
    paint_tag(frame, 20, rover_x, rover_y, ROVER_PATCH_MM, rover_heading)
    return frame


def snap_to_aisle(point):
    x = float(np.clip(point[0], 0.0, BOARD_WIDTH_MM))
    y = float(np.clip(point[1], 0.0, BOARD_HEIGHT_MM))
    nearest_vertical = min(VERTICAL_AISLES_X, key=lambda lane_x: abs(x - lane_x))
    nearest_horizontal = min(
        HORIZONTAL_AISLES_Y, key=lambda lane_y: abs(y - lane_y)
    )
    if (
        abs(x - nearest_vertical) <= AISLE_SNAP_TOLERANCE_MM
        and abs(y - nearest_horizontal) <= AISLE_SNAP_TOLERANCE_MM
    ):
        if nearest_horizontal == ORIGIN[1] and nearest_vertical == ORIGIN[0]:
            return ORIGIN
        if nearest_horizontal != ORIGIN[1]:
            return nearest_vertical, nearest_horizontal
    if (
        abs(x - ORIGIN[0]) <= AISLE_SNAP_TOLERANCE_MM
        and abs(y - ORIGIN[1]) <= AISLE_SNAP_TOLERANCE_MM
    ):
        return ORIGIN
    cross_aisle_rows = HORIZONTAL_AISLES_Y[1:]
    if abs(y - nearest_horizontal) <= AISLE_SNAP_TOLERANCE_MM and (
        nearest_horizontal in cross_aisle_rows
    ):
        return x, nearest_horizontal
    if abs(x - nearest_vertical) <= AISLE_SNAP_TOLERANCE_MM:
        return nearest_vertical, y
    candidates = [
        (x, lane_y) for lane_y in cross_aisle_rows
    ] + [
        (lane_x, y) for lane_x in VERTICAL_AISLES_X
    ]
    return min(
        candidates,
        key=lambda candidate: abs(candidate[0] - x) + abs(candidate[1] - y),
    )


def aisle_route(start, goal):
    """Find a shortest Manhattan route using only the open aisle centerlines."""
    start = snap_to_aisle(start)
    goal = snap_to_aisle(goal)
    if start == goal:
        return [start]

    graph = {}

    def connect(first, second):
        graph.setdefault(first, []).append(second)
        graph.setdefault(second, []).append(first)

    base_x = sorted(set(VERTICAL_AISLES_X + RACK_BAY_X))
    for lane_y in HORIZONTAL_AISLES_Y:
        row_x = {ORIGIN[0]} if lane_y == ORIGIN[1] else set(base_x)
        if abs(start[1] - lane_y) < 0.01:
            row_x.add(start[0])
        if abs(goal[1] - lane_y) < 0.01:
            row_x.add(goal[0])
        row = [(x, lane_y) for x in sorted(row_x)]
        for first, second in zip(row, row[1:]):
            connect(first, second)

    for lane_x in VERTICAL_AISLES_X:
        column_y = set(HORIZONTAL_AISLES_Y)
        if abs(start[0] - lane_x) < 0.01:
            column_y.add(start[1])
        if abs(goal[0] - lane_x) < 0.01:
            column_y.add(goal[1])
        column = [(lane_x, y) for y in sorted(column_y)]
        for first, second in zip(column, column[1:]):
            connect(first, second)

    heuristic = lambda point: abs(point[0] - goal[0]) + abs(point[1] - goal[1])
    frontier = [(heuristic(start), 0.0, start)]
    came_from = {}
    cost = {start: 0.0}
    while frontier:
        _, current_cost, current = heapq.heappop(frontier)
        if current == goal:
            route = [goal]
            while route[-1] != start:
                route.append(came_from[route[-1]])
            return list(reversed(route))
        if current_cost > cost[current]:
            continue
        for neighbor in graph.get(current, ()):
            edge_cost = abs(neighbor[0] - current[0]) + abs(neighbor[1] - current[1])
            candidate_cost = current_cost + edge_cost
            if candidate_cost >= cost.get(neighbor, float("inf")):
                continue
            cost[neighbor] = candidate_cost
            came_from[neighbor] = current
            heapq.heappush(
                frontier,
                (candidate_cost + heuristic(neighbor), candidate_cost, neighbor),
            )
    return []


class FloorPlanCanvas(QWidget):
    def __init__(self, window):
        super().__init__()
        self.window = window
        self._static_background = None
        self.setMinimumSize(780, 650)

    def invalidate_static(self):
        self._static_background = None
        self.update()

    def world_to_screen(self, x, y):
        scale = min((self.width() - 115) / BOARD_WIDTH_MM,
                    (self.height() - 115) / BOARD_HEIGHT_MM)
        origin_x = 78 + (self.width() - 115 - BOARD_WIDTH_MM * scale) / 2
        origin_y = 40 + (self.height() - 115 - BOARD_HEIGHT_MM * scale) / 2
        return origin_x + x * scale, origin_y + y * scale

    def resizeEvent(self, event):
        self._static_background = None
        super().resizeEvent(event)

    def paintEvent(self, event):
        if (
            self._static_background is None
            or self._static_background.size() != self.size()
        ):
            self._static_background = QPixmap(self.size())
            self._static_background.fill(QColor(LIGHT_BG))
            background_painter = QPainter(self._static_background)
            background_painter.setRenderHint(
                QPainter.RenderHint.Antialiasing
            )
            self._draw_board(background_painter)
            self._draw_legend(background_painter)
            background_painter.end()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.drawPixmap(0, 0, self._static_background)
        self._draw_route(painter)
        tl = self.world_to_screen(0, 0)
        br = self.world_to_screen(BOARD_WIDTH_MM, BOARD_HEIGHT_MM)
        self._draw_rover(painter, (br[0] - tl[0]) / BOARD_WIDTH_MM)
        painter.end()

    def _draw_board(self, painter):
        tl = self.world_to_screen(0, 0)
        br = self.world_to_screen(700, 300)
        scale = (br[0] - tl[0]) / 700
        board_rect = QRectF(tl[0], tl[1], br[0] - tl[0], br[1] - tl[1])
        painter.setPen(QPen(QColor("#AAB7C5"), 1.2))
        painter.setBrush(QColor("#FFFFFF"))
        painter.drawRect(board_rect)

        painter.setFont(QFont("Noto Sans", 7))
        x_unit_mm = BOARD_WIDTH_MM / 30.0
        y_unit_mm = BOARD_HEIGHT_MM / 14.0
        for unit in range(31):
            x = unit * x_unit_mm
            sx, _ = self.world_to_screen(x, 0)
            painter.setPen(QPen(QColor(GRID_COLOR), 0.8))
            painter.drawLine(QPointF(sx, tl[1]), QPointF(sx, br[1]))
            painter.setPen(QPen(QColor("#64748B"), 1))
            painter.drawLine(QPointF(sx, br[1]), QPointF(sx, br[1] + 4))
            if unit % 5 == 0 or unit == 30:
                painter.drawText(
                    QPointF(sx - 15, br[1] + 17),
                    f"{unit} / {x:.0f}",
                )
        for unit in range(15):
            y = unit * y_unit_mm
            _, sy = self.world_to_screen(0, y)
            painter.setPen(QPen(QColor(GRID_COLOR), 0.8))
            painter.drawLine(QPointF(tl[0], sy), QPointF(br[0], sy))
            painter.setPen(QPen(QColor("#64748B"), 1))
            painter.drawLine(QPointF(tl[0] - 4, sy), QPointF(tl[0], sy))
            if unit % 2 == 0 or unit == 14:
                painter.drawText(
                    QPointF(tl[0] - 49, sy + 3), f"{unit} / {y:.0f}"
                )
        painter.setPen(QPen(QColor("#475569"), 1))
        painter.drawText(
            QPointF((tl[0] + br[0]) / 2 - 60, br[1] + 45),
            "X axis  ·  0–30 units  /  0–700 mm",
        )
        painter.save()
        painter.translate(20, (tl[1] + br[1]) / 2 + 70)
        painter.rotate(-90)
        painter.drawText(0, 0, "Y axis  ·  0–14 units  /  0–300 mm")
        painter.restore()

        for rack in RACKS:
            self._draw_rack(painter, rack, scale)
        self._draw_anchors(painter, scale)
        self._draw_home_pad(painter, scale)

    def _draw_home_pad(self, painter, scale):
        sx, sy = self.world_to_screen(*ORIGIN)
        side = 20 * scale
        pad = QRectF(sx - side / 2, sy - side / 2, side, side)
        painter.setPen(QPen(QColor("#93C5FD"), 1.2))
        painter.setBrush(QColor("#EFF6FF"))
        painter.drawRoundedRect(pad, 4, 4)
        painter.setFont(QFont("Noto Sans", 6, QFont.Weight.Bold))
        painter.setPen(QColor("#1D4ED8"))
        painter.drawText(
            QRectF(sx + side / 2 + 3, sy - 13, 76, 13),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            "HOME / ORIGIN",
        )

    def _draw_rack(self, painter, rack, scale):
        cx, cy = self.world_to_screen(rack["x"], rack["y"])
        width = (rack["right"] - rack["left"]) * scale
        height = (rack["bottom"] - rack["top"]) * scale
        rect = QRectF(
            cx - width/2,
            cy - height/2,
            width,
            height,
        )
        painter.setPen(QPen(QColor(GREEN if rack["target"] else "#64748B"),
                            2 if rack["target"] else 1.4))
        painter.setBrush(QColor("#DCFCE7" if rack["target"] else "#E2E8F0"))
        painter.drawRoundedRect(rect, 5, 5)
        stripe_pen = QPen(QColor("#EAB308"), 3)
        stripe_pen.setStyle(Qt.PenStyle.DashLine)
        painter.setPen(stripe_pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(rect.adjusted(-2, -2, 2, 2))
        painter.save()
        painter.setClipRect(rect.adjusted(-4, -4, 4, 4))
        for offset in range(-int(height), int(width) + int(height), 10):
            painter.setPen(QPen(QColor("#EAB308"), 3))
            painter.drawLine(
                QPointF(rect.left() + offset, rect.top() - 3),
                QPointF(rect.left() + offset + 8, rect.top() + 5),
            )
            painter.setPen(QPen(QColor("#1F2937"), 2))
            painter.drawLine(
                QPointF(rect.left() + offset, rect.bottom() - 5),
                QPointF(rect.left() + offset + 8, rect.bottom() + 3),
            )
        painter.restore()
        box_w, box_h = width / 5.0, height * 0.52
        for index in range(3):
            bx = rect.left() + width * (0.12 + index * 0.29)
            box = QRectF(bx, cy - box_h/2, box_w, box_h)
            painter.setPen(QPen(QColor("#9A6B3F"), 1))
            painter.setBrush(QColor("#C99A6B"))
            painter.drawRect(box)
            painter.drawLine(
                QPointF(box.center().x(), box.top()),
                QPointF(box.center().x(), box.bottom()),
            )
        painter.setPen(QColor(INK))
        painter.setFont(QFont("Noto Sans", 8, QFont.Weight.Bold))
        painter.drawText(
            QRectF(rect.left(), rect.top() - 19, width, 16),
            Qt.AlignmentFlag.AlignCenter,
            rack["name"],
        )
        painter.setFont(QFont("Noto Sans", 6))
        painter.drawText(
            QRectF(rect.left() - 3, rect.bottom() + 1, width + 6, 12),
            Qt.AlignmentFlag.AlignCenter,
            rack["sku"],
        )

    def _draw_anchors(self, painter, scale):
        texture_w = 16
        for tag_id, (x, y) in ANCHORS_MM.items():
            sx, sy = self.world_to_screen(x, y)
            side = texture_w
            painter.drawImage(
                QRectF(sx-side/2, sy-side/2, side, side),
                make_tag_qimage(tag_id),
            )
            painter.setPen(QPen(QColor(BLUE), 1.4))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(QRectF(sx-side/2, sy-side/2, side, side))
            painter.setPen(QColor("#334155"))
            painter.setFont(QFont("Noto Sans", 6, QFont.Weight.Bold))
            painter.drawText(QPointF(sx + side/2 + 2, sy + 2), f"TAG-{tag_id:02d}")

    def _draw_route(self, painter):
        route = self.window.route
        upcoming = route[self.window.route_index:]
        if upcoming:
            current = self.window.pose or {
                "x_mm": self.window.ground_x,
                "y_mm": self.window.ground_y,
            }
            coordinates = [(current["x_mm"], current["y_mm"]), *upcoming]
            points = [QPointF(*self.world_to_screen(x, y))
                      for x, y in coordinates]
            path = QPainterPath(points[0])
            for point in points[1:]:
                path.lineTo(point)
            pen = QPen(QColor("#60A5FA"), 2.5, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)
            self._draw_chevrons(painter, points, QColor("#60A5FA"), 6)

        if len(self.window.traversed) > 1:
            traversed = [
                QPointF(*self.world_to_screen(x, y))
                for x, y in self.window.traversed
            ]
            path = QPainterPath(traversed[0])
            for point in traversed[1:]:
                path.lineTo(point)
            painter.setPen(QPen(QColor("#10B981"), 3.2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)
            self._draw_chevrons(painter, traversed, QColor(BLUE), 10)

    @staticmethod
    def _draw_chevrons(painter, points, color, stride):
        painter.save()
        painter.setPen(QPen(color, 1.8))
        for index in range(1, len(points), stride):
            start = points[index - 1]
            end = points[index]
            dx, dy = end.x() - start.x(), end.y() - start.y()
            length = np.hypot(dx, dy)
            if length < 1:
                continue
            ux, uy = dx / length, dy / length
            tip = end
            back = QPointF(tip.x() - 7 * ux, tip.y() - 7 * uy)
            side = QPointF(-uy * 4, ux * 4)
            painter.drawLine(tip, back + side)
            painter.drawLine(tip, back - side)
        painter.restore()

    def _draw_rover(self, painter, scale):
        sx, sy = self.world_to_screen(self.window.ground_x, self.window.ground_y)
        painter.save()
        painter.translate(sx, sy)
        painter.rotate(self.window.ground_heading)
        fov = QPainterPath()
        fov.moveTo(0, 0)
        for angle in np.linspace(-40, 40, 17):
            radians = np.radians(angle)
            fov.lineTo(
                ROVER_FOV_RADIUS_MM * np.cos(radians) * scale,
                ROVER_FOV_RADIUS_MM * np.sin(radians) * scale,
            )
        fov.closeSubpath()
        painter.fillPath(fov, QColor(37, 99, 235, 34))
        painter.setPen(QPen(QColor("#1D4ED8"), 1.5))
        painter.setBrush(QColor("#3B82F6"))
        body = QRectF(
            -ROVER_BODY_MM / 2 * scale,
            -ROVER_BODY_MM / 2 * scale,
            ROVER_BODY_MM * scale,
            ROVER_BODY_MM * scale,
        )
        painter.drawRoundedRect(body, 4*scale, 4*scale)
        painter.setPen(QPen(QColor("#1E293B"), 2))
        for wx in (-13, 13):
            for wy in (-13, 13):
                painter.setBrush(QColor("#334155"))
                painter.drawRoundedRect(
                    QRectF((wx-3)*scale, (wy-2.5)*scale, 6*scale, 5*scale),
                    2, 2,
                )
        tag_size = ROVER_TAG_MM * scale
        painter.drawImage(
            QRectF(-tag_size/2, -tag_size/2, tag_size, tag_size),
            make_tag_qimage(20),
        )
        painter.setPen(QPen(QColor("#FFFFFF"), max(1, 2*scale)))
        painter.drawLine(
            QPointF(0, 0), QPointF(ROVER_BODY_MM/2 * scale, 0)
        )
        painter.restore()

        pose = self.window.pose
        pose_text = "Live Pose: (Vision pending)" if pose is None else (
            f"Live Pose: (X: {pose['x_mm']:.1f} mm, "
            f"Y: {pose['y_mm']:.1f} mm, θ: {pose['angle_deg']:.1f}°)"
        )
        painter.setFont(QFont("Noto Sans", 8, QFont.Weight.DemiBold))
        text_w = painter.fontMetrics().horizontalAdvance(pose_text)
        callout = QRectF(sx + 25, sy - 37, text_w + 16, 25)
        painter.setPen(QPen(QColor("#BFDBFE"), 1))
        painter.setBrush(QColor(255, 255, 255, 235))
        painter.drawRoundedRect(callout, 5, 5)
        painter.setPen(QColor("#1E3A8A"))
        painter.drawText(callout.adjusted(8, 0, -4, 0),
                         Qt.AlignmentFlag.AlignVCenter, pose_text)

    def _draw_legend(self, painter):
        card = QRectF(18, 18, 218, 144)
        painter.setPen(QPen(QColor("#CBD5E1"), 1))
        painter.setBrush(QColor(255, 255, 255, 245))
        painter.drawRoundedRect(card, 8, 8)
        entries = [
            ("Storage Racks", "#CBD5E1"),
            ("Target Rack", "#DCFCE7"),
            ("Mobile Rover + Tag 20", "#3B82F6"),
            ("Stationary AprilTags 0–11", "#111827"),
            ("Planned Route", "#60A5FA"),
            ("Vision Breadcrumb Trail", "#10B981"),
        ]
        painter.setFont(QFont("Noto Sans", 8))
        for index, (label, color) in enumerate(entries):
            y = 41 + index * 19
            painter.setPen(QPen(QColor(color), 2))
            if index >= 4:
                dash_pen = QPen(QColor(color), 2)
                if index == 4:
                    dash_pen.setStyle(Qt.PenStyle.DashLine)
                painter.setPen(dash_pen)
                painter.drawLine(31, y, 56, y)
            else:
                painter.setBrush(QColor(color))
                painter.drawRoundedRect(QRectF(31, y-6, 18, 12), 2, 2)
            painter.setPen(QColor(INK))
            painter.drawText(64, y+4, label)


class _CameraFeed(QWidget):
    def __init__(self):
        super().__init__()
        self.image = None
        self.status_message = ""
        self.setMinimumSize(780, 650)

    def set_frame(self, frame):
        self.status_message = ""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, channels = rgb.shape
        self.image = QImage(
            rgb.data, w, h, channels*w, QImage.Format.Format_RGB888
        ).copy()
        self.update()

    def set_status_message(self, message):
        self.image = None
        self.status_message = message
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#E2E8F0"))
        if self.image is not None:
            pixmap = QPixmap.fromImage(self.image).scaled(
                self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            painter.drawPixmap(
                (self.width()-pixmap.width())//2,
                (self.height()-pixmap.height())//2,
                pixmap,
            )
        elif self.status_message:
            painter.setPen(QColor("#334155"))
            painter.setFont(QFont("Noto Sans", 11, QFont.Weight.DemiBold))
            painter.drawText(
                self.rect().adjusted(40, 30, -40, -30),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                self.status_message,
            )


class ManualMissionDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Manual Mission Builder")
        self.setMinimumWidth(420)
        self._route_points = []
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            "Build an ordered route from rack bays or custom aisle coordinates."
        ))

        rack_row = QHBoxLayout()
        self.rack_select = QComboBox()
        for rack in RACKS:
            self.rack_select.addItem(
                f"{rack['name']} — {rack['sku']}", rack["key"]
            )
        add_rack = QPushButton("Add Rack Bay")
        add_rack.clicked.connect(self._add_rack)
        rack_row.addWidget(self.rack_select, 1)
        rack_row.addWidget(add_rack)
        layout.addLayout(rack_row)

        coordinate_row = QHBoxLayout()
        self.x_input = QDoubleSpinBox()
        self.x_input.setRange(0.0, BOARD_WIDTH_MM)
        self.x_input.setDecimals(1)
        self.x_input.setSuffix(" mm X")
        self.y_input = QDoubleSpinBox()
        self.y_input.setRange(0.0, BOARD_HEIGHT_MM)
        self.y_input.setDecimals(1)
        self.y_input.setSuffix(" mm Y")
        add_coordinate = QPushButton("Add Aisle Coordinate")
        add_coordinate.clicked.connect(self._add_coordinate)
        coordinate_row.addWidget(self.x_input)
        coordinate_row.addWidget(self.y_input)
        coordinate_row.addWidget(add_coordinate)
        layout.addLayout(coordinate_row)

        self.stops = QListWidget()
        layout.addWidget(self.stops)
        edit_row = QHBoxLayout()
        remove = QPushButton("Remove Selected Stop")
        remove.clicked.connect(self._remove_selected)
        clear = QPushButton("Clear Route")
        clear.clicked.connect(self._clear_route)
        edit_row.addWidget(remove)
        edit_row.addWidget(clear)
        layout.addLayout(edit_row)

        actions = QHBoxLayout()
        actions.addStretch()
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        run = QPushButton("Run Manual Mission")
        run.setObjectName("primary")
        run.clicked.connect(self._accept_route)
        actions.addWidget(cancel)
        actions.addWidget(run)
        layout.addLayout(actions)

    def _append_stop(self, point, label, rack_key=None):
        x, y = point
        item = QListWidgetItem(label)
        item.setData(Qt.ItemDataRole.UserRole, (x, y, rack_key))
        self.stops.addItem(item)

    def _add_rack(self):
        key = self.rack_select.currentData()
        rack = rack_by_key(key)
        x, y = rack_bay(rack)
        self._append_stop((x, y), f"{rack['name']} bay  ({x:.0f}, {y:.0f})", key)

    def _add_coordinate(self):
        point = (self.x_input.value(), self.y_input.value())
        aisle_point = snap_to_aisle(point)
        note = ""
        if np.hypot(point[0] - aisle_point[0], point[1] - aisle_point[1]) > 0.1:
            note = f" → snapped to ({aisle_point[0]:.1f}, {aisle_point[1]:.1f})"
        self._append_stop(
            aisle_point,
            f"Aisle coordinate  ({aisle_point[0]:.1f}, {aisle_point[1]:.1f}){note}",
        )

    def _remove_selected(self):
        row = self.stops.currentRow()
        if row >= 0:
            self.stops.takeItem(row)

    def _clear_route(self):
        self.stops.clear()

    def _accept_route(self):
        if self.stops.count() == 0:
            QMessageBox.warning(
                self, "Empty Mission", "Add at least one rack or aisle waypoint."
            )
            return
        self._route_points = [
            self.stops.item(index).data(Qt.ItemDataRole.UserRole)
            for index in range(self.stops.count())
        ]
        self.accept()

    @property
    def route_points(self):
        return list(self._route_points)


class RackEditorDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Edit Rack Labels & Inventory")
        self.resize(620, 420)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            "Edit the displayed rack ID and stored item label. Physical tag IDs stay fixed."
        ))
        self.table = QTableWidget(len(RACKS), 2)
        self.table.setHorizontalHeaderLabels(["Rack ID", "Stored Item / SKU"])
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        for row, rack in enumerate(RACKS):
            self.table.setItem(row, 0, QTableWidgetItem(rack["name"]))
            self.table.setItem(row, 1, QTableWidgetItem(rack["sku"]))
        layout.addWidget(self.table)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def values(self):
        return {
            rack["key"]: (
                self.table.item(row, 0).text().strip(),
                self.table.item(row, 1).text().strip(),
            )
            for row, rack in enumerate(RACKS)
        }


class SimulationWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("DISHA DARSHAK | Warehouse Digital Twin")
        self.resize(1600, 960)
        self.setStyleSheet("""
            QMainWindow, QWidget { background: #F1F5F9; color: #263548;
                font-family: "Noto Sans", "Segoe UI", sans-serif; font-size: 9pt; }
            QGroupBox { background: #FFFFFF; border: 1px solid #D7E0E9;
                border-radius: 8px; margin-top: 12px; padding: 12px 10px 10px;
                font-weight: 700; color: #334155; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px;
                padding: 0 5px; background: #FFFFFF; color: #64748B; }
            QLabel { background: transparent; color: #334155; }
            QPushButton, QComboBox { background: #FFFFFF; border: 1px solid #CBD5E1;
                border-radius: 5px; padding: 7px 9px; color: #263548; }
            QPushButton:hover { background: #EFF6FF; border-color: #93C5FD; }
            QPushButton#primary { background: #2563EB; color: white;
                font-weight: 700; border-color: #2563EB; }
            QPushButton#primary:hover { background: #1D4ED8; }
            QTableWidget { background: white; alternate-background-color: #F8FAFC;
                gridline-color: #E2E8F0; border: 1px solid #D7E0E9;
                border-radius: 5px; font-size: 8pt; }
            QHeaderView::section { background: #EAF0F6; color: #475569;
                border: 0; padding: 3px; font-size: 7pt; font-weight: 700; }
            QCheckBox { spacing: 7px; color: #334155; }
        """)
        self.vision = VisionCore()
        self.ground_x, self.ground_y, self.ground_heading = *ORIGIN, 0.0
        self.pose = None
        self.physical_pose = None
        self.route = []
        self.route_index = 0
        self.route_stops = {}
        self.traversed = []
        self.mission_active = False
        self.paused = False
        self.mission_final_heading = None
        self.active_rack_key = None
        self.active_rack_until = 0.0
        self.obstacles_enabled = False
        self.frame_index = 0
        self.start_time = time.monotonic()
        self.telemetry = []
        self.last_result = None
        self._camera_background = None
        self._camera_background_key = None
        self.physical_capture = None
        self.physical_camera_device = None
        self.physical_vision = None
        self.physical_background_device = None
        self.latest_physical_frame = None
        self.latest_physical_result = None
        self.physical_camera_sources = []
        self._physical_cameras_scanned = False
        self._physical_retry_after = 0.0
        self._last_animation = time.monotonic()
        self._build_ui()
        self._animation_timer = QTimer(self)
        self._animation_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._animation_timer.timeout.connect(self.animate)
        self._animation_timer.start(16)
        self._vision_timer = QTimer(self)
        self._vision_timer.timeout.connect(self.tick)
        self._vision_timer.start(100)
        QTimer.singleShot(0, self.tick)

    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(14, 12, 14, 14)
        layout.setSpacing(9)
        header = QHBoxLayout()
        title = QLabel("DISHA DARSHAK  /  WAREHOUSE FLOOR-PLAN DIGITAL TWIN")
        title.setStyleSheet("font-size: 16pt; font-weight: 800; color: #1E293B;")
        header.addWidget(title)
        header.addStretch()
        header.addWidget(QLabel("700 × 300 mm  |  AprilTag 36h11"))
        layout.addLayout(header)

        body = QHBoxLayout()
        left_layout = QVBoxLayout()
        switch_row = QHBoxLayout()
        switch_row.addWidget(QLabel("VIEW"))
        self.view_switcher = QComboBox()
        self.view_switcher.addItems([
            "Digital Twin Floor Map (Annotated)",
            "Overhead Camera Feed (Raw / Warped Vision Overlay)",
            "Live Physical USB Camera (Real Hardware Feed)",
        ])
        switch_row.addWidget(self.view_switcher)
        switch_row.addWidget(QLabel("CAMERA"))
        self.camera_select = QComboBox()
        self.camera_select.addItem("Select a physical camera…", -1)
        self.camera_select.setMinimumWidth(180)
        self.camera_select.currentIndexChanged.connect(
            self.select_physical_camera
        )
        switch_row.addWidget(self.camera_select)
        refresh_cameras = QPushButton("Refresh Cameras")
        refresh_cameras.clicked.connect(self.refresh_physical_cameras)
        switch_row.addWidget(refresh_cameras)
        switch_row.addStretch()
        left_layout.addLayout(switch_row)

        self.physical_camera_tools = QWidget()
        physical_tools_row = QHBoxLayout(self.physical_camera_tools)
        physical_tools_row.setContentsMargins(0, 0, 0, 0)
        physical_tools_row.addWidget(QLabel("PHYSICAL FEED"))
        self.physical_feed_mode = QComboBox()
        self.physical_feed_mode.addItems([
            "Rectified Top-Down View (700 × 300 mm)",
            "Raw Camera Feed (Annotated)",
        ])
        self.physical_feed_mode.currentIndexChanged.connect(
            self._refresh_physical_feed
        )
        physical_tools_row.addWidget(self.physical_feed_mode)
        self.capture_background_button = QPushButton(
            "Capture Empty Board (BG)"
        )
        self.capture_background_button.clicked.connect(
            self._capture_empty_board_background
        )
        physical_tools_row.addWidget(self.capture_background_button)
        self.background_status = QLabel("BG: not captured")
        physical_tools_row.addWidget(self.background_status)
        physical_tools_row.addStretch()
        self.physical_camera_tools.hide()
        left_layout.addWidget(self.physical_camera_tools)

        self.views = QStackedWidget()
        self.map_canvas = FloorPlanCanvas(self)
        self.camera_feed = _CameraFeed()
        self.physical_camera_feed = _CameraFeed()
        self.views.addWidget(self.map_canvas)
        self.views.addWidget(self.camera_feed)
        self.views.addWidget(self.physical_camera_feed)
        self.view_switcher.currentIndexChanged.connect(self.change_view)
        left_layout.addWidget(self.views, 1)
        body.addLayout(left_layout, 2)

        right = QVBoxLayout()
        mission = QGroupBox("MISSION QUEUE")
        mission_layout = QVBoxLayout(mission)
        self.target_select = QComboBox()
        self._refresh_mission_options()
        self.target_select.currentIndexChanged.connect(
            self.update_target_highlight
        )
        mission_layout.addWidget(self.target_select)
        buttons = QHBoxLayout()
        start = QPushButton("Start Mission")
        start.setObjectName("primary")
        start.clicked.connect(self.start_mission)
        pause = QPushButton("Pause")
        pause.clicked.connect(self.pause_mission)
        reset = QPushButton("Reset Rover")
        reset.clicked.connect(self.reset_rover)
        buttons.addWidget(start)
        buttons.addWidget(pause)
        buttons.addWidget(reset)
        mission_layout.addLayout(buttons)
        tools = QHBoxLayout()
        manual = QPushButton("Manual Mission Builder")
        manual.clicked.connect(self.open_manual_mission)
        edit_racks = QPushButton("Edit Rack Labels")
        edit_racks.clicked.connect(self.edit_rack_labels)
        tools.addWidget(manual)
        tools.addWidget(edit_racks)
        mission_layout.addLayout(tools)
        self.obstacles_check = QCheckBox("Untagged aisle obstacles")
        self.obstacles_check.toggled.connect(self.toggle_obstacles)
        mission_layout.addWidget(self.obstacles_check)
        right.addWidget(mission)

        status = QGroupBox("DIGITAL MAP & LIVE POSE")
        grid = QGridLayout(status)
        self.status_values = {}
        self.status_labels = {}
        for row, (key, name) in enumerate([
            ("pose", "Rover Pose"),
            ("ground_pose", "Ground Truth Pose"),
            ("tracking", "Overhead Tracking"),
            ("homography", "Homography"),
            ("route", "Rack Tag Detection"),
            ("target", "Target Rack Status"),
            ("error", "Live Localization Error"),
        ]):
            label = QLabel(name)
            grid.addWidget(label, row, 0)
            value = QLabel("--")
            value.setStyleSheet("font-weight: 700; color: #1E3A8A;")
            grid.addWidget(value, row, 1)
            self.status_labels[key] = label
            self.status_values[key] = value
        right.addWidget(status)

        telemetry = QGroupBox("LIVE TELEMETRY")
        telemetry_layout = QVBoxLayout(telemetry)
        self.table = QTableWidget(0, 8)
        self.table.setAlternatingRowColors(True)
        self.table.setHorizontalHeaderLabels([
            "Time", "VX mm", "VY mm", "GX mm", "GY mm", "Error mm",
            "Vision θ", "Ground θ",
        ])
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        telemetry_layout.addWidget(self.table)
        export = QPushButton("Export CSV")
        export.clicked.connect(self.export_csv)
        telemetry_layout.addWidget(export)
        right.addWidget(telemetry, 1)
        body.addLayout(right, 1)
        layout.addLayout(body, 1)

    def _refresh_mission_options(self):
        selected = self.target_select.currentData() if hasattr(
            self, "target_select"
        ) else None
        self.target_select.clear()
        self.target_select.addItem(
            "Full Warehouse Patrol (All 9 Racks: A01–C03)", "patrol"
        )
        for key in ("RACK-B02", "RACK-A02", "RACK-C03"):
            rack = rack_by_key(key)
            self.target_select.addItem(
                f"Fetch: {rack['sku']} -> {rack['name']}",
                f"fetch:{key}",
            )
        self.target_select.addItem(
            "Multi-Pick Order: A01 -> B03 -> C02 -> Origin", "multi_pick"
        )
        self.target_select.addItem(
            "Cross-Aisle Transfer: RACK-C01 -> RACK-A03", "cross_aisle"
        )
        self.target_select.addItem(
            "Return to Origin (45, 54)", "origin"
        )
        if selected is not None:
            index = self.target_select.findData(selected)
            if index >= 0:
                self.target_select.setCurrentIndex(index)

    def update_target_highlight(self, index):
        data = self.target_select.itemData(index) if index >= 0 else None
        target_rack = (
            data.split(":", 1)[1]
            if isinstance(data, str) and data.startswith("fetch:")
            else None
        )
        self._set_highlight(target_rack)

    def _set_highlight(self, rack_key):
        changed = False
        for rack in RACKS:
            target = rack["key"] == rack_key
            if rack["target"] != target:
                rack["target"] = target
                changed = True
        if changed and hasattr(self, "map_canvas"):
            self.map_canvas.invalidate_static()
            self._camera_background_key = None

    def _selected_fetch_key(self):
        data = self.target_select.currentData()
        return data.split(":", 1)[1] if (
            isinstance(data, str) and data.startswith("fetch:")
        ) else None

    def _update_highlight(self):
        if self.active_rack_key and time.monotonic() >= self.active_rack_until:
            self.active_rack_key = None
        self._set_highlight(self.active_rack_key or self._selected_fetch_key())

    def _rack_route_point(self, key):
        rack = rack_by_key(key)
        x, y = rack_bay(rack)
        return x, y, key

    def _mission_waypoints(self, command):
        if command == "patrol":
            return [
                (ORIGIN[0], ORIGIN[1], None),
                self._rack_route_point("RACK-A01"),
                self._rack_route_point("RACK-A02"),
                self._rack_route_point("RACK-A03"),
                (447.0, 114.0, None),
                (447.0, 184.0, None),
                self._rack_route_point("RACK-B03"),
                self._rack_route_point("RACK-B02"),
                self._rack_route_point("RACK-B01"),
                (242.0, 184.0, None),
                (242.0, 248.0, None),
                self._rack_route_point("RACK-C01"),
                self._rack_route_point("RACK-C02"),
                self._rack_route_point("RACK-C03"),
                (ORIGIN[0], ORIGIN[1], None),
            ], 0.0
        if command.startswith("fetch:"):
            return [self._rack_route_point(command.split(":", 1)[1])], -90.0
        if command == "multi_pick":
            return [
                self._rack_route_point("RACK-A01"),
                self._rack_route_point("RACK-B03"),
                self._rack_route_point("RACK-C02"),
                (ORIGIN[0], ORIGIN[1], None),
            ], 0.0
        if command == "cross_aisle":
            return [
                self._rack_route_point("RACK-C01"),
                self._rack_route_point("RACK-A03"),
            ], -90.0
        if command == "origin":
            return [(ORIGIN[0], ORIGIN[1], None)], 0.0
        return [], None

    def _install_route(self, waypoints, final_heading):
        start = (
            (self.pose["x_mm"], self.pose["y_mm"])
            if self.pose is not None
            else (self.ground_x, self.ground_y)
        )
        self.route = [snap_to_aisle(start)]
        self.route_stops = {}
        for x, y, rack_key in waypoints:
            leg = aisle_route(self.route[-1], (x, y))
            if not leg:
                QMessageBox.warning(
                    self, "Route Error", f"No aisle route found to ({x:.1f}, {y:.1f})."
                )
                self.route = []
                return False
            self.route.extend(leg[1:])
            if rack_key:
                self.route_stops[len(self.route) - 1] = rack_key
        self.route_index = 1 if len(self.route) > 1 else len(self.route)
        self.mission_final_heading = final_heading
        self.mission_active = bool(self.route) and (
            self.route_index < len(self.route) or final_heading is not None
        )
        self.paused = False
        if self.pose is not None:
            point = (self.pose["x_mm"], self.pose["y_mm"])
            if not self.traversed:
                self.traversed.append(point)
        self.map_canvas.update()
        return True

    def start_mission(self):
        command = self.target_select.currentData()
        waypoints, final_heading = self._mission_waypoints(command)
        if not waypoints:
            return
        if self._install_route(waypoints, final_heading):
            self.active_rack_key = None
            self._update_highlight()

    def open_manual_mission(self):
        dialog = ManualMissionDialog(self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            if self._install_route(dialog.route_points, None):
                self.active_rack_key = None
                self._update_highlight()

    def edit_rack_labels(self):
        dialog = RackEditorDialog(self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        for key, (name, sku) in dialog.values().items():
            if not name or not sku:
                QMessageBox.warning(
                    self, "Invalid Rack Labels",
                    "Rack IDs and stored item labels cannot be empty.",
                )
                return
        for rack in RACKS:
            rack["name"], rack["sku"] = dialog.values()[rack["key"]]
        self._refresh_mission_options()
        self._camera_background_key = None
        self.map_canvas.invalidate_static()
        self._update_status(self.last_result or {
            "anchors": [], "mode": "SEARCHING"
        })

    def pause_mission(self):
        self.paused = not self.paused

    def reset_rover(self):
        self.ground_x, self.ground_y, self.ground_heading = *ORIGIN, 0.0
        self.pose = None
        self.route = []
        self.route_stops = {}
        self.traversed = []
        self.route_index = 0
        self.mission_active = False
        self.mission_final_heading = None
        self.active_rack_key = None
        self._update_highlight()
        self.vision.tagged_track_states.clear()
        self.table.setRowCount(0)
        self.telemetry.clear()
        self.map_canvas.update()

    def toggle_obstacles(self, enabled):
        self.obstacles_enabled = enabled
        self.vision.detect_untagged_enabled = enabled
        self._camera_background_key = None

    def _activate_rack(self, key):
        self.active_rack_key = key
        self.active_rack_until = time.monotonic() + 1.5
        self._update_highlight()

    def _move_rover(self, dt):
        if not self.mission_active or self.paused or self.pose is None:
            return
        if self.route_index >= len(self.route):
            if self.mission_final_heading is None:
                self.mission_active = False
                return
            error = (
                self.mission_final_heading - self.pose["angle_deg"] + 180
            ) % 360 - 180
            if abs(error) <= HEADING_TOLERANCE_DEG:
                self.ground_heading = self.mission_final_heading % 360
                self.mission_active = False
                return
            turn_rate = np.clip(error * 2.0, -90.0, 90.0)
            self.ground_heading = (self.ground_heading + turn_rate * dt) % 360
            return
        target_x, target_y = self.route[self.route_index]
        previous_x, previous_y = self.route[self.route_index - 1]
        horizontal = abs(target_x - previous_x) > 0.5
        axis_error = (
            target_x - self.pose["x_mm"]
            if horizontal
            else target_y - self.pose["y_mm"]
        )
        distance = abs(axis_error)
        if distance <= 0.75:
            self.ground_x, self.ground_y = target_x, target_y
            completed_index = self.route_index
            self.route_index += 1
            if completed_index in self.route_stops:
                self._activate_rack(self.route_stops[completed_index])
            return
        desired = (
            0.0 if axis_error > 0 and horizontal else
            180.0 if horizontal else
            90.0 if axis_error > 0 else -90.0
        )
        error = (desired - self.pose["angle_deg"] + 180) % 360 - 180
        if abs(error) > HEADING_TOLERANCE_DEG:
            turn_rate = np.clip(error * 2.0, -90.0, 90.0)
            self.ground_heading = (self.ground_heading + turn_rate * dt) % 360
            return
        self.ground_heading = desired % 360
        speed = min(75.0, distance / 0.1)
        step = np.sign(axis_error) * speed * dt
        if horizontal:
            self.ground_x += step
        else:
            self.ground_y += step

    def _annotated_frame(self, frame, result):
        output = frame.copy()

        def draw_wire(points, label, color, thickness):
            polygon = np.asarray(points, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(
                output, [polygon], True, color, thickness, cv2.LINE_AA
            )
            x = int(np.min(polygon[:, 0, 0]))
            y = max(15, int(np.min(polygon[:, 0, 1]) - 5))
            cv2.putText(
                output, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (255, 255, 255), 3, cv2.LINE_AA,
            )
            cv2.putText(
                output, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, color, 1, cv2.LINE_AA,
            )

        for detection in result["detections"]:
            if detection.tag_id in ANCHORS_MM:
                color = localization.ANCHOR_COLOR_BGR
                label = f"Anchor {detection.tag_id}"
                thickness = 2
            elif detection.tag_id == 20:
                color = localization.TAGGED_COLOR_BGR
                label = "Rover Tag 20"
                thickness = 3
            else:
                continue
            draw_wire(detection.corners, label, color, thickness)
        for object_id, detection, _stable in result["untagged"]:
            draw_wire(
                detection["box_px"],
                f"Carton {object_id}",
                localization.UNTAGGED_COLOR_BGR,
                2,
            )
        if result["transform"] is not None:
            board_to_warp = np.array([
                [localization.RECTIFIED_PIXELS_PER_MM, 0, 0],
                [0, localization.RECTIFIED_PIXELS_PER_MM, 0],
                [0, 0, 1],
            ], dtype=np.float64)
            return cv2.warpPerspective(
                output, board_to_warp @ result["transform"],
                (localization.WARP_W, localization.WARP_H),
            )
        return output

    def change_view(self, index):
        self.views.setCurrentIndex(index)
        self.physical_camera_tools.setVisible(index == 2)
        self.physical_feed_mode.setEnabled(index == 2)
        self.capture_background_button.setEnabled(
            index == 2 and self.physical_capture is not None
        )
        if index != 2:
            self._release_physical_camera()
            if hasattr(self, "_vision_timer"):
                self._vision_timer.setInterval(100)
            return

        self.pose = {
            "x_mm": self.ground_x,
            "y_mm": self.ground_y,
            "angle_deg": self.ground_heading,
        }
        self._vision_timer.setInterval(33)
        self._physical_retry_after = 0.0
        if self.physical_vision is None:
            try:
                self.physical_vision = PhysicalCameraVision()
            except (ImportError, RuntimeError) as exc:
                self.physical_camera_feed.set_status_message(
                    f"Unable to initialize AprilTag vision: {exc}"
                )
                self.status_values["tracking"].setText("Vision unavailable")
                return
        if not self._physical_cameras_scanned:
            self.refresh_physical_cameras()
        else:
            self.select_physical_camera()

    def refresh_physical_cameras(self):
        sources = camera.discover_camera_sources()
        self.physical_camera_sources = sources
        self._physical_cameras_scanned = True
        self.camera_select.blockSignals(True)
        self.camera_select.clear()
        self.camera_select.addItem("Select a physical camera…", -1)
        selected_index = 0
        for source_index, source in enumerate(sources):
            self.camera_select.addItem(source["label"], source_index)
            if selected_index == 0 and source.get("external", False):
                selected_index = source_index + 1
        self.camera_select.setCurrentIndex(selected_index)
        self.camera_select.blockSignals(False)
        if self.view_switcher.currentIndex() == 2:
            self.select_physical_camera()

    def select_physical_camera(self, _index=None):
        if self.view_switcher.currentIndex() != 2:
            return
        source_index = self.camera_select.currentData()
        if source_index is None or source_index < 0:
            self._release_physical_camera()
            self.physical_pose = None
            self.physical_camera_feed.set_status_message(
                PHYSICAL_CAMERA_SELECT_MESSAGE
            )
            self._update_status(
                {"anchors": [], "mode": "Camera not selected"},
                physical=True,
            )
            return
        source = self.physical_camera_sources[source_index]
        if (
            self.physical_vision is not None
            and self.physical_background_device is not None
            and self.physical_background_device != source["label"]
        ):
            self.physical_vision.clear_background()
            self.physical_background_device = None
            self.background_status.setText("BG: not captured")
        self._open_physical_camera(source)

    def _open_physical_camera(self, device):
        self._release_physical_camera()
        if self.physical_vision is None:
            self.physical_camera_feed.set_status_message(
                "AprilTag vision is not initialized"
            )
            return False
        capture = camera.get_camera_source(device)
        if capture is not None:
            capture.set(cv2.CAP_PROP_FPS, 30)
            capture.set(cv2.CAP_PROP_CONVERT_RGB, 1)
            self.physical_capture = capture
            self.physical_camera_device = device["label"]
            self.physical_vision.reset()
            self.physical_pose = None
            self.latest_physical_frame = None
            self.latest_physical_result = None
            self.capture_background_button.setEnabled(
                self.view_switcher.currentIndex() == 2
            )
            return True
        self._physical_retry_after = time.monotonic() + 2.0
        self.physical_pose = None
        self.physical_camera_feed.set_status_message(
            f"{PHYSICAL_CAMERA_ERROR}\nSelected: {device['label']}"
        )
        self._update_status(
            {"anchors": [], "mode": "Camera unavailable"},
            physical=True,
        )
        return False

    def _release_physical_camera(self):
        if self.physical_capture is not None:
            self.physical_capture.release()
        self.physical_capture = None
        self.physical_camera_device = None
        self.capture_background_button.setEnabled(False)

    @staticmethod
    def _physical_warp_geometry(result):
        board_to_warp = np.array([
            [1.0, 0.0, 0.0],
            [0.0, -1.0, localization.BOARD_H_MM],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        image_to_warp = board_to_warp @ result["transform"]
        anchor_zero = next(
            (anchor for anchor in result["anchors"] if anchor.tag_id == 0),
            None,
        )
        anchor_zero_point = (
            np.asarray(anchor_zero.center, dtype=np.float32).reshape(1, 2)
            if anchor_zero is not None
            else np.asarray(
                [localization.BOARD_ANCHORS_MM[0]], dtype=np.float32
            )
        )
        projected = localization.LocalizationMixin.transform_points(
            anchor_zero_point,
            image_to_warp if anchor_zero is not None else board_to_warp,
        )[0]
        rotated = (
            projected[0] > localization.BOARD_W_MM / 2.0
            and projected[1] > localization.BOARD_H_MM / 2.0
        )
        return image_to_warp, rotated

    @staticmethod
    def _warehouse_points_to_rectified(points, rotated):
        mapped = np.asarray(points, dtype=np.float32).reshape(-1, 2).copy()
        if not rotated:
            mapped[:, 0] = localization.BOARD_W_MM - mapped[:, 0]
            mapped[:, 1] = localization.BOARD_H_MM - mapped[:, 1]
        return mapped

    def _draw_warehouse_ar_overlay(self, frame, rotated):
        height, width = frame.shape[:2]
        fill_layer = frame.copy()
        for rack in RACKS:
            corners = self._warehouse_points_to_rectified(
                [
                    (rack["left"], rack["top"]),
                    (rack["right"], rack["bottom"]),
                ],
                rotated,
            )
            left = int(np.clip(round(float(corners[:, 0].min())), 0, width - 1))
            right = int(np.clip(round(float(corners[:, 0].max())), 0, width - 1))
            top = int(np.clip(round(float(corners[:, 1].min())), 0, height - 1))
            bottom = int(np.clip(round(float(corners[:, 1].max())), 0, height - 1))
            fill = (220, 252, 231) if rack["target"] else (225, 233, 241)
            cv2.rectangle(fill_layer, (left, top), (right, bottom), fill, -1)
        cv2.addWeighted(fill_layer, 0.34, frame, 0.66, 0.0, dst=frame)

        for rack in RACKS:
            corners = self._warehouse_points_to_rectified(
                [
                    (rack["left"], rack["top"]),
                    (rack["right"], rack["bottom"]),
                ],
                rotated,
            )
            left = int(round(float(corners[:, 0].min())))
            right = int(round(float(corners[:, 0].max())))
            top = int(round(float(corners[:, 1].min())))
            bottom = int(round(float(corners[:, 1].max())))
            color = (54, 160, 74) if rack["target"] else (105, 121, 139)
            cv2.rectangle(frame, (left, top), (right, bottom), color, 1)
            label = rack["name"]
            (text_width, text_height), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.34, 1
            )
            label_left = max(0, (left + right - text_width) // 2)
            label_top = max(text_height + 2, top - 3)
            cv2.putText(
                frame,
                label,
                (label_left, label_top),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.34,
                (48, 62, 78),
                1,
                cv2.LINE_AA,
            )

        route_points = []
        if self.route_index < len(self.route):
            route_points = self._warehouse_points_to_rectified([
                (self.ground_x, self.ground_y),
                *self.route[self.route_index:],
            ], rotated)
        dash_color = (250, 165, 96)
        for start, end in zip(route_points, route_points[1:]):
            delta = np.asarray(end, dtype=np.float32) - start
            length = float(np.linalg.norm(delta))
            if length <= 0.0:
                continue
            direction = delta / length
            for offset in np.arange(0.0, length, 14.0):
                first = np.rint(
                    np.asarray(start) + direction * offset
                ).astype(int)
                last = np.rint(
                    np.asarray(start) + direction * min(offset + 8.0, length)
                ).astype(int)
                cv2.line(
                    frame,
                    tuple(first),
                    tuple(last),
                    dash_color,
                    2,
                    cv2.LINE_AA,
                )

        if len(self.traversed) > 1:
            trail = np.rint(
                self._warehouse_points_to_rectified(self.traversed, rotated)
            ).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(
                frame, [trail], False, (16, 185, 129), 3, cv2.LINE_AA
            )
        if self.traversed:
            last_point = self._warehouse_points_to_rectified(
                [self.traversed[-1]], rotated
            )[0]
            last = tuple(np.rint(last_point).astype(int))
            cv2.circle(frame, last, 4, (16, 185, 129), -1, cv2.LINE_AA)

        center = self._warehouse_points_to_rectified(
            [(self.ground_x, self.ground_y)], rotated
        )[0]
        angle = np.radians(
            self.ground_heading if rotated else self.ground_heading + 180.0
        )
        rotation = np.array([
            [np.cos(angle), -np.sin(angle)],
            [np.sin(angle), np.cos(angle)],
        ])
        half = ROVER_BODY_MM / 2.0
        body = np.array([
            [-half, -half], [half, -half],
            [half, half], [-half, half],
        ], dtype=np.float32)
        body = np.rint(body @ rotation.T + center).astype(np.int32)
        body_polygon = body.reshape(-1, 1, 2)
        cv2.fillPoly(frame, [body_polygon], (230, 150, 50), cv2.LINE_AA)
        cv2.polylines(
            frame, [body_polygon], True, (29, 78, 216), 2, cv2.LINE_AA
        )
        tag_size = int(ROVER_TAG_MM)
        tag = np.rot90(make_tag_texture(20), 2).copy()
        tag = cv2.resize(
            tag, (tag_size, tag_size), interpolation=cv2.INTER_NEAREST
        )
        tag_rotation = cv2.getRotationMatrix2D(
            ((tag_size - 1) / 2.0, (tag_size - 1) / 2.0),
            -float(np.degrees(angle)),
            1.0,
        )
        tag = cv2.warpAffine(
            tag, tag_rotation, (tag_size, tag_size),
            flags=cv2.INTER_NEAREST,
            borderValue=255,
        )
        tag = cv2.cvtColor(tag, cv2.COLOR_GRAY2BGR)
        tag_left = int(round(center[0] - tag_size / 2.0))
        tag_top = int(round(center[1] - tag_size / 2.0))
        x0, x1 = max(0, tag_left), min(width, tag_left + tag_size)
        y0, y1 = max(0, tag_top), min(height, tag_top + tag_size)
        if x0 < x1 and y0 < y1:
            frame[y0:y1, x0:x1] = tag[
                y0 - tag_top:y1 - tag_top,
                x0 - tag_left:x1 - tag_left,
            ]
            cv2.rectangle(frame, (x0, y0), (x1 - 1, y1 - 1), (29, 78, 216), 1)
        arrow_end = tuple(np.rint(
            center + np.array([np.cos(angle), np.sin(angle)]) * 22.0
        ).astype(int))
        rover_center = tuple(np.rint(center).astype(int))
        cv2.arrowedLine(
            frame,
            rover_center,
            arrow_end,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
            tipLength=0.35,
        )
        cv2.putText(
            frame,
            "ROVER TAG 20",
            (rover_center[0] + 22, rover_center[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (29, 78, 216),
            1,
            cv2.LINE_AA,
        )

    def _annotated_physical_frame(self, frame, result):
        if self.physical_feed_mode.currentIndex() != 0:
            output = frame.copy()

            def draw_raw_box(points, label, color, thickness):
                polygon = np.rint(points).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(
                    output, [polygon], True, color, thickness, cv2.LINE_AA
                )
                x = int(np.min(polygon[:, 0, 0]))
                y = max(20, int(np.min(polygon[:, 0, 1]) - 7))
                cv2.putText(
                    output, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 3, cv2.LINE_AA,
                )
                cv2.putText(
                    output, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, color, 1, cv2.LINE_AA,
                )

            for detection in result["anchors"]:
                draw_raw_box(
                    detection.corners,
                    f"Anchor {detection.tag_id}",
                    localization.ANCHOR_COLOR_BGR,
                    2,
                )
            for tag_id, tracked in result["tagged_detections"].items():
                pose = tracked["pose"]
                draw_raw_box(
                    tracked["detection"].corners,
                    f"Tag {tag_id} ({pose['x_mm']:.0f}, {pose['y_mm']:.0f}, "
                    f"{pose['angle_deg']:.0f} deg)",
                    localization.TAGGED_COLOR_BGR,
                    3,
                )
            for object_id, detection, stable in result["untagged"]:
                draw_raw_box(
                    detection["box_px"],
                    f"Obj {object_id} ({stable['x_mm']:.0f}, "
                    f"{stable['y_mm']:.0f})",
                    localization.UNTAGGED_COLOR_BGR,
                    2,
                )
            return output

        if result["transform"] is None:
            return None
        image_to_warp, rotated = self._physical_warp_geometry(result)
        rectified = cv2.warpPerspective(
            frame,
            image_to_warp,
            (
                int(localization.BOARD_W_MM),
                int(localization.BOARD_H_MM),
            ),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )
        if rotated:
            rectified = cv2.rotate(rectified, cv2.ROTATE_180)

        self._draw_warehouse_ar_overlay(rectified, rotated)

        def warped_points(points):
            points = localization.LocalizationMixin.transform_points(
                np.asarray(points, dtype=np.float32), image_to_warp
            )
            if rotated:
                points[:, 0] = rectified.shape[1] - 1 - points[:, 0]
                points[:, 1] = rectified.shape[0] - 1 - points[:, 1]
            return np.rint(points).astype(np.int32).reshape(-1, 1, 2)

        def draw_rectified_box(points, label, color, thickness):
            polygon = warped_points(points)
            cv2.polylines(
                rectified, [polygon], True, color, thickness, cv2.LINE_AA
            )
            x = int(np.min(polygon[:, 0, 0]))
            y = max(12, int(np.min(polygon[:, 0, 1]) - 4))
            cv2.putText(
                rectified,
                label,
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.34,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                rectified,
                label,
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.34,
                color,
                1,
                cv2.LINE_AA,
            )

        for detection in result["anchors"]:
            draw_rectified_box(
                detection.corners,
                f"Anchor {detection.tag_id}",
                localization.ANCHOR_COLOR_BGR,
                2,
            )
        for tag_id, tracked in result["tagged_detections"].items():
            pose = tracked["pose"]
            x_mm = (
                localization.BOARD_W_MM - pose["x_mm"]
                if rotated else pose["x_mm"]
            )
            y_mm = pose["y_mm"] if rotated else (
                localization.BOARD_H_MM - pose["y_mm"]
            )
            draw_rectified_box(
                tracked["detection"].corners,
                f"Tag {tag_id} ({x_mm:.0f}, {y_mm:.0f})",
                localization.TAGGED_COLOR_BGR,
                3,
            )
        for object_id, detection, stable in result["untagged"]:
            x_mm = (
                localization.BOARD_W_MM - stable["x_mm"]
                if rotated else stable["x_mm"]
            )
            y_mm = stable["y_mm"] if rotated else (
                localization.BOARD_H_MM - stable["y_mm"]
            )
            draw_rectified_box(
                detection["box_px"],
                f"Obj {object_id} ({x_mm:.0f}, {y_mm:.0f})",
                localization.UNTAGGED_COLOR_BGR,
                2,
            )
        return rectified

    def _refresh_physical_feed(self, _index=None):
        if (
            self.latest_physical_frame is None
            or self.latest_physical_result is None
        ):
            return
        frame = self._annotated_physical_frame(
            self.latest_physical_frame, self.latest_physical_result
        )
        if frame is None:
            self.physical_camera_feed.set_status_message(
                "Waiting for 4 reference anchors to rectify the 700 × 300 mm board"
            )
            return
        self.physical_camera_feed.set_frame(frame)

    def _capture_empty_board_background(self):
        if (
            self.physical_vision is None
            or self.latest_physical_frame is None
            or self.physical_camera_device is None
        ):
            self.background_status.setText("BG: camera unavailable")
            return
        self.physical_vision.capture_background(self.latest_physical_frame)
        self.physical_background_device = self.physical_camera_device
        self.background_status.setText("BG: captured")

    def _tick_physical_camera(self):
        if self.physical_vision is None:
            return
        if self.physical_capture is None:
            source_index = self.camera_select.currentData()
            if (
                source_index is not None
                and source_index >= 0
                and time.monotonic() >= self._physical_retry_after
            ):
                self.select_physical_camera()
            return

        read_ok, frame = camera.read_frame(self.physical_capture)
        if not read_ok or frame is None:
            self._release_physical_camera()
            self._physical_retry_after = time.monotonic() + 2.0
            self.physical_pose = None
            self.latest_physical_frame = None
            self.latest_physical_result = None
            self.physical_camera_feed.set_status_message(
                PHYSICAL_CAMERA_ERROR
            )
            result = {"anchors": [], "mode": "Camera unavailable"}
            self._update_status(result, physical=True)
            self._record_telemetry(result, physical=True)
            return

        self.latest_physical_frame = frame.copy()
        result = self.physical_vision.process(frame)
        self.latest_physical_result = result
        self.last_result = result
        self.physical_pose = result["rover"]
        self._update_status(result, physical=True)
        self._refresh_physical_feed()
        self._record_telemetry(result, physical=True)

    def tick(self):
        if self.view_switcher.currentIndex() == 2:
            self._tick_physical_camera()
            return
        self._update_highlight()
        target_key = next(
            (rack["key"] for rack in RACKS if rack["target"]), None
        )
        background_key = (self.obstacles_enabled, target_key)
        if background_key != self._camera_background_key:
            self._camera_background = make_camera_background(
                self.obstacles_enabled, target_key
            )
            self._camera_background_key = background_key
        frame = make_camera_frame(
            self.ground_x,
            self.ground_y,
            self.ground_heading,
            self.obstacles_enabled,
            self._camera_background,
        )
        result = self.vision.localize(frame)
        self.last_result = result
        if result["rover"] is not None:
            self.pose = {
                "x_mm": result["rover"]["x_mm"],
                "y_mm": result["rover"]["y_mm"],
                "angle_deg": result["rover"]["angle_deg"],
            }
            point = (self.pose["x_mm"], self.pose["y_mm"])
            if (
                not self.traversed
                or np.hypot(
                    point[0] - self.traversed[-1][0],
                    point[1] - self.traversed[-1][1],
                ) >= 0.5
            ):
                self.traversed.append(point)
        self._update_status(result)
        if self.view_switcher.currentIndex() == 1:
            self.camera_feed.set_frame(self._annotated_frame(frame, result))
        self._record_telemetry(result)

    def animate(self):
        now = time.monotonic()
        dt = min(now - self._last_animation, 0.05)
        self._last_animation = now
        if self.view_switcher.currentIndex() == 2:
            self.pose = {
                "x_mm": self.ground_x,
                "y_mm": self.ground_y,
                "angle_deg": self.ground_heading,
            }
            self._move_rover(dt)
            self.pose = {
                "x_mm": self.ground_x,
                "y_mm": self.ground_y,
                "angle_deg": self.ground_heading,
            }
            point = (self.ground_x, self.ground_y)
            if (
                not self.traversed
                or np.hypot(
                    point[0] - self.traversed[-1][0],
                    point[1] - self.traversed[-1][1],
                ) >= 0.5
            ):
                self.traversed.append(point)
            self._update_highlight()
            self.map_canvas.update()
            return
        self._move_rover(dt)
        self._update_highlight()
        self.map_canvas.update()

    def _update_status(self, result, physical=False):
        if physical:
            self.status_labels["ground_pose"].setText(
                "Physical Object (VX, VY, θ)"
            )
            self.status_values["pose"].setText(
                f"({self.ground_x:.1f}, {self.ground_y:.1f}, "
                f"{self.ground_heading:.1f}°)"
            )
            if self.physical_pose is None:
                self.status_values["ground_pose"].setText(
                    "No physical object detected"
                )
                self.status_values["route"].setText(
                    "No board object detected"
                )
                self.status_values["target"].setText(
                    "Waiting for tagged or untagged object"
                )
            else:
                physical_pose = self.physical_pose
                self.status_values["ground_pose"].setText(
                    f"VX {physical_pose['x_mm']:.1f}, "
                    f"VY {physical_pose['y_mm']:.1f}, "
                    f"θ {physical_pose['angle_deg']:.1f}°"
                )
                overlay_x = (
                    localization.BOARD_W_MM - physical_pose["x_mm"]
                )
                overlay_y = physical_pose["y_mm"]
                nearest = min(
                    RACKS,
                    key=lambda rack: np.hypot(
                        overlay_x - rack["x"], overlay_y - rack["y"]
                    ),
                )
                self.status_values["route"].setText(
                    f"Nearest zone: {nearest['key']}"
                )
                self.status_values["target"].setText(
                    f"{nearest['key']} · {nearest['sku']}"
                )

            reprojection_error = result.get("error")
            self.status_values["error"].setText(
                f"Homography reprojection: {reprojection_error:.2f} mm"
                if reprojection_error is not None
                else "Not localized"
            )
            self.status_values["tracking"].setText(
                f"{'ACTIVE' if len(result['anchors']) == 12 else 'SEARCHING'}"
                f" — {len(result['anchors'])}/12 Anchors"
            )
            self.status_values["homography"].setText(result["mode"])
            return

        self.status_labels["ground_pose"].setText("Ground Truth Pose")
        if self.pose is None:
            if len(result["anchors"]) == 12:
                pose_message = "Waiting for rover tag"
            else:
                pose_message = "Vision pending"
            self.status_values["pose"].setText(pose_message)
            self.status_values["error"].setText("Not localized")
        else:
            self.status_values["pose"].setText(
                f"({self.pose['x_mm']:.1f}, {self.pose['y_mm']:.1f}, "
                f"{self.pose['angle_deg']:.1f}°)"
            )
            error = float(np.hypot(
                self.pose["x_mm"] - self.ground_x,
                self.pose["y_mm"] - self.ground_y,
            ))
            heading_error = abs(
                (self.pose["angle_deg"] - self.ground_heading + 180) % 360 - 180
            )
            self.status_values["error"].setText(
                f"{error:.2f} mm · θ {heading_error:.2f}°"
            )
        self.status_values["ground_pose"].setText(
            f"({self.ground_x:.1f}, {self.ground_y:.1f}, "
            f"{(self.ground_heading + 180) % 360 - 180:.1f}°)"
        )
        count = len(result["anchors"])
        self.status_values["tracking"].setText(
            f"{'ACTIVE' if count == 12 else 'SEARCHING'} — {count}/12 Anchors"
        )
        self.status_values["homography"].setText(result["mode"])

        command = self.target_select.currentData()
        next_rack_key = next(
            (
                self.route_stops[index]
                for index in sorted(self.route_stops)
                if index >= self.route_index
            ),
            None,
        )
        display_key = (
            self.active_rack_key
            or next_rack_key
            or self._selected_fetch_key()
        )
        if display_key:
            target_rack = rack_by_key(display_key)
            self.status_values["route"].setText(
                f"TAG-04 -> {target_rack['tag']}"
            )
            self.status_values["target"].setText(
                f"{target_rack['name']} Located: {target_rack['sku']}"
            )
        elif self.route:
            self.status_values["route"].setText("Aisle inspection route")
            self.status_values["target"].setText(
                "Patrol: 9 rack bays queued"
                if command == "patrol"
                else "Warehouse route active"
            )
        else:
            self.status_values["route"].setText("—")
            self.status_values["target"].setText("No active target")

    def _record_telemetry(self, result, physical=False):
        self.frame_index += 1
        if self.frame_index % 2:
            return
        measurement = self.physical_pose if physical else self.pose
        vision_x = "" if measurement is None else f"{measurement['x_mm']:.2f}"
        vision_y = "" if measurement is None else f"{measurement['y_mm']:.2f}"
        error = ""
        vision_heading = ""
        if measurement is not None:
            vision_heading = f"{measurement['angle_deg']:.1f}"
            if not physical:
                position_error = np.hypot(
                    measurement['x_mm'] - self.ground_x,
                    measurement['y_mm'] - self.ground_y,
                )
                error = f"{position_error:.2f}"
        if physical and result.get("error") is not None:
            error = f"{result['error']:.2f}"
        elapsed = time.monotonic() - self.start_time
        row_data = [
            f"{elapsed:.1f}", vision_x, vision_y,
            "" if physical else f"{self.ground_x:.2f}",
            "" if physical else f"{self.ground_y:.2f}", error,
            vision_heading,
            "" if physical else f"{(self.ground_heading + 180) % 360 - 180:.1f}",
        ]
        self.telemetry.append(row_data)
        row = self.table.rowCount()
        self.table.insertRow(row)
        for column, value in enumerate(row_data):
            self.table.setItem(row, column, QTableWidgetItem(value))
        if self.table.rowCount() > 150:
            self.table.removeRow(0)

    def closeEvent(self, event):
        self._vision_timer.stop()
        self._animation_timer.stop()
        self._release_physical_camera()
        if self.physical_vision is not None:
            self.physical_vision.close()
        event.accept()

    def export_csv(self):
        path = Path(__file__).resolve().with_name("warehouse_telemetry.csv")
        with path.open("w", newline="") as output:
            writer = csv.writer(output)
            writer.writerow([
                "time_s", "vision_x_mm", "vision_y_mm",
                "ground_x_mm", "ground_y_mm", "error_mm",
                "vision_heading_deg", "ground_heading_deg",
            ])
            writer.writerows(self.telemetry)
        QMessageBox.information(
            self, "CSV Exported", f"Saved telemetry to:\n{path}"
        )


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = SimulationWindow()
    window.show()
    sys.exit(app.exec())
