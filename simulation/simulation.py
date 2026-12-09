import csv
import heapq
import sys
import time
from collections import deque
from functools import lru_cache
from itertools import permutations
from pathlib import Path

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
    QPushButton,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pupil_apriltags import Detector

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import gantry_app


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


class VisionCore(gantry_app.GantryTrackerApp):
    """Runs the existing tracker pipeline against the simulation's rendered frame."""

    def __init__(self):
        QMainWindow.__init__(self)
        self.transform_cache = None
        self.last_reprojection_error = None
        self.locked_homography = None
        self.locked_anchor_centers = {}
        self.locked_anchors = []
        self.locked_center_transform = None
        self.locked_reprojection_error = None
        self.locked_local_homographies = {}
        self.homography_candidates = deque(
            maxlen=gantry_app.HOMOGRAPHY_LOCK_FRAMES
        )
        self.candidate_anchor_centers = {}
        self.tagged_track_states = {}
        self.untagged_tracks = {}
        self.next_object_id = 1
        self.detect_untagged_enabled = False
        self.shadow_cutoff_slider = _SimpleValue(30)
        self.spin_min_area = _SimpleValue(150.0)
        self.spin_max_area = _SimpleValue(gantry_app.OBJECT_MAX_AREA_MM2)
        self.detector = Detector(
            families="tag36h11",
            nthreads=4,
            quad_decimate=1.0,
            quad_sigma=0.0,
            refine_edges=1,
            decode_sharpening=0.35,
        )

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
                ordered = gantry_app.GantryTrackerApp.tag_corners_in_canonical_order(
                    anchor
                )
            else:
                projected = gantry_app.GantryTrackerApp.transform_points(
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
            == set(gantry_app.BOARD_ANCHORS_MM)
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
        gray = gantry_app.frame_to_grayscale(frame)
        detections = self.detector.detect(gray)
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
            center = self.transform_points(
                np.asarray(detection.center, dtype=np.float32).reshape(1, 2),
                local,
            )[0]
            if not self.inside_board(center):
                continue
            corners_px = self.tag_corners_in_canonical_order(detection)
            corners_mm = self.transform_points(corners_px, local)
            edge = corners_mm[1] - corners_mm[0]
            angle = float(np.degrees(np.arctan2(edge[1], edge[0])))
            tag_state = self.tagged_track_states.setdefault(
                20, {"missed_frames": 0}
            )
            self.update_display_filter(
                tag_state,
                {
                    "x_mm": float(center[0]),
                    "y_mm": float(center[1]),
                    "angle_deg": angle,
                    "area_mm2": abs(
                        float(cv2.contourArea(corners_mm.astype(np.float32)))
                    ),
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
        self.setMinimumSize(780, 650)

    def set_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, channels = rgb.shape
        self.image = QImage(
            rgb.data, w, h, channels*w, QImage.Format.Format_RGB888
        ).copy()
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
            gantry_app.QMessageBox.warning(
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
        ])
        switch_row.addWidget(self.view_switcher)
        switch_row.addStretch()
        left_layout.addLayout(switch_row)
        self.views = QStackedWidget()
        self.map_canvas = FloorPlanCanvas(self)
        self.camera_feed = _CameraFeed()
        self.views.addWidget(self.map_canvas)
        self.views.addWidget(self.camera_feed)
        self.view_switcher.currentIndexChanged.connect(self.views.setCurrentIndex)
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
        for row, (key, name) in enumerate([
            ("pose", "Rover Pose"),
            ("ground_pose", "Ground Truth Pose"),
            ("tracking", "Overhead Tracking"),
            ("homography", "Homography"),
            ("route", "Rack Tag Detection"),
            ("target", "Target Rack Status"),
            ("error", "Live Localization Error"),
        ]):
            grid.addWidget(QLabel(name), row, 0)
            value = QLabel("--")
            value.setStyleSheet("font-weight: 700; color: #1E3A8A;")
            grid.addWidget(value, row, 1)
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
                gantry_app.QMessageBox.warning(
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
                gantry_app.QMessageBox.warning(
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
                color = gantry_app.ANCHOR_COLOR_BGR
                label = f"Anchor {detection.tag_id}"
                thickness = 2
            elif detection.tag_id == 20:
                color = gantry_app.TAGGED_COLOR_BGR
                label = "Rover Tag 20"
                thickness = 3
            else:
                continue
            draw_wire(detection.corners, label, color, thickness)
        for object_id, detection, _stable in result["untagged"]:
            draw_wire(
                detection["box_px"],
                f"Carton {object_id}",
                gantry_app.UNTAGGED_COLOR_BGR,
                2,
            )
        if result["transform"] is not None:
            board_to_warp = np.array([
                [gantry_app.RECTIFIED_PIXELS_PER_MM, 0, 0],
                [0, -gantry_app.RECTIFIED_PIXELS_PER_MM, gantry_app.WARP_H],
                [0, 0, 1],
            ], dtype=np.float64)
            return cv2.warpPerspective(
                output, board_to_warp @ result["transform"],
                (gantry_app.WARP_W, gantry_app.WARP_H),
            )
        return output

    def tick(self):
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
        self._move_rover(dt)
        self._update_highlight()
        self.map_canvas.update()

    def _update_status(self, result):
        if self.pose is None:
            self.status_values["pose"].setText(
                "Waiting for rover tag" if len(result["anchors"]) == 12
                else "Vision pending"
            )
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

    def _record_telemetry(self, result):
        self.frame_index += 1
        if self.frame_index % 2:
            return
        vision_x = "" if self.pose is None else f"{self.pose['x_mm']:.2f}"
        vision_y = "" if self.pose is None else f"{self.pose['y_mm']:.2f}"
        error = ""
        vision_heading = ""
        if self.pose is not None:
            error = f"{np.hypot(self.pose['x_mm']-self.ground_x, self.pose['y_mm']-self.ground_y):.2f}"
            vision_heading = f"{self.pose['angle_deg']:.1f}"
        elapsed = time.monotonic() - self.start_time
        row_data = [
            f"{elapsed:.1f}", vision_x, vision_y,
            f"{self.ground_x:.2f}", f"{self.ground_y:.2f}", error,
            vision_heading,
            f"{(self.ground_heading + 180) % 360 - 180:.1f}",
        ]
        self.telemetry.append(row_data)
        row = self.table.rowCount()
        self.table.insertRow(row)
        for column, value in enumerate(row_data):
            self.table.setItem(row, column, QTableWidgetItem(value))
        if self.table.rowCount() > 150:
            self.table.removeRow(0)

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
        gantry_app.QMessageBox.information(
            self, "CSV Exported", f"Saved telemetry to:\n{path}"
        )


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = SimulationWindow()
    window.show()
    sys.exit(app.exec())
