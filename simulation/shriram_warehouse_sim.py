"""Standalone Shriram Namkeen commercial warehouse simulation."""

import csv
import heapq
import math
import sys
import time
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)


WORLD_W = 12.0
WORLD_H = 8.0
ORIGIN = (0.8, 0.8)
CABIN_LEFT = 0.1
CABIN_TOP = 0.05
CABIN_WIDTH = 1.4
CABIN_HEIGHT = 0.9
RACK_Z_M = 2.0
FRAME_W = 720
FRAME_H = 480
OVERLAP_X = 0.9
OVERLAP_Y = 0.6
X_LANES = (0.8, 3.3, 6.0, 8.7, 11.2)
Y_LANES = (0.8, 2.4, 4.0, 5.6, 7.2)
BG = "#F1F5F9"
INK = "#263548"
BLUE = "#2563EB"
GREEN = "#16A34A"

PRODUCTS = [
    ("Aloo Bhujia", 1450),
    ("Chana Chor Garam", 1280),
    ("Moong Dal", 1520),
    ("Khatta Meetha", 1340),
    ("Navratan Mixture", 1490),
    ("Ratlami Sev", 1380),
    ("Masala Peanuts", 1220),
    ("Nylon Sev", 1310),
    ("Bakarwadi", 1650),
    ("Butter Chakli", 1580),
    ("Soan Papdi (Box)", 1750),
    ("Bhel Mix", 1190),
    ("Hing Jeera Chana", 1260),
    ("Cornflakes Mixture", 1420),
    ("Sev Bhujia", 1360),
    ("Royal Dry Fruit Mix", 2250),
]

# Each camera owns four rack tags; racks are grouped into four 2 x 2 zones.
RACKS = []
for index, (name, price) in enumerate(PRODUCTS):
    camera_index = index // 4
    local_index = index % 4
    quadrant_x = camera_index % 2
    quadrant_y = camera_index // 2
    x = (1.8 if quadrant_x == 0 else 7.8) + (local_index % 2) * 2.35
    y = (1.45 if quadrant_y == 0 else 5.0) + (local_index // 2) * 1.55
    RACKS.append({
        "id": f"RACK-{index + 1:02d}",
        "tag": index,
        "name": name,
        "price": price,
        "stock": 20,
        "hsn": "2106",
        "x": x,
        "y": y,
        "camera": camera_index,
    })

CAMERA_NAMES = ("CAM-01", "CAM-02", "CAM-03", "CAM-04")
CAMERA_COLORS = ("#2563EB", "#7C3AED", "#0891B2", "#DB7C14")


def camera_bounds(camera_index):
    left = 0.0 if camera_index % 2 == 0 else 6.0 - OVERLAP_X
    right = 6.0 + OVERLAP_X if camera_index % 2 == 0 else WORLD_W
    top = 0.0 if camera_index < 2 else 4.0 - OVERLAP_Y
    bottom = 4.0 + OVERLAP_Y if camera_index < 2 else WORLD_H
    return left, top, right, bottom


@lru_cache(maxsize=32)
def april_tag_texture(tag_id):
    aruco = getattr(cv2, "aruco", None)
    if aruco is None:
        raise RuntimeError(
            "OpenCV contrib is required to generate AprilTag 36h11 markers."
        )
    dictionary = aruco.getPredefinedDictionary(aruco.DICT_APRILTAG_36h11)
    if hasattr(aruco, "generateImageMarker"):
        marker = aruco.generateImageMarker(dictionary, tag_id, 160)
    else:
        marker = aruco.drawMarker(dictionary, tag_id, 160)
    return cv2.copyMakeBorder(
        marker, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255
    )


def tag_qimage(tag_id):
    image = cv2.cvtColor(april_tag_texture(tag_id), cv2.COLOR_GRAY2RGBA)
    return QImage(
        image.data,
        image.shape[1],
        image.shape[0],
        image.strides[0],
        QImage.Format.Format_RGBA8888,
    ).copy()


def _point_on_grid_line(point, line_value):
    return abs(point - line_value) < 1e-5


def _edge_blocked(first, second, blocked_edges):
    for edge in blocked_edges:
        a, b = tuple(edge)
        if abs(a[1] - b[1]) < 1e-8 and abs(first[1] - a[1]) < 1e-8:
            low, high = sorted((a[0], b[0]))
            segment_low, segment_high = sorted((first[0], second[0]))
            if segment_low < high - 1e-8 and segment_high > low + 1e-8:
                return True
        if abs(a[0] - b[0]) < 1e-8 and abs(first[0] - a[0]) < 1e-8:
            low, high = sorted((a[1], b[1]))
            segment_low, segment_high = sorted((first[1], second[1]))
            if segment_low < high - 1e-8 and segment_high > low + 1e-8:
                return True
    return False


def aisle_route(start, goal, blocked_edges=()):
    """A* route along connected aisle centerlines, avoiding blocked spans."""
    start = (round(float(start[0]), 5), round(float(start[1]), 5))
    goal = (round(float(goal[0]), 5), round(float(goal[1]), 5))
    if start == goal:
        return [start]

    nodes = set((x, y) for x in X_LANES for y in Y_LANES)
    nodes.update((start, goal))
    graph = {node: [] for node in nodes}

    def connect_line(points):
        points.sort()
        for first, second in zip(points, points[1:]):
            if _edge_blocked(first, second, blocked_edges):
                continue
            distance = abs(first[0] - second[0]) + abs(first[1] - second[1])
            graph[first].append((second, distance))
            graph[second].append((first, distance))

    for y in Y_LANES:
        row = [point for point in nodes if _point_on_grid_line(point[1], y)]
        row.sort(key=lambda point: point[0])
        connect_line(row)
    for x in X_LANES:
        column = [point for point in nodes if _point_on_grid_line(point[0], x)]
        column.sort(key=lambda point: point[1])
        connect_line(column)

    heuristic = lambda point: abs(point[0] - goal[0]) + abs(point[1] - goal[1])
    frontier = [(heuristic(start), 0.0, start)]
    costs = {start: 0.0}
    previous = {}
    while frontier:
        _, cost, current = heapq.heappop(frontier)
        if current == goal:
            route = [goal]
            while route[-1] != start:
                route.append(previous[route[-1]])
            return list(reversed(route))
        if cost > costs[current]:
            continue
        for neighbor, distance in graph[current]:
            next_cost = cost + distance
            if next_cost >= costs.get(neighbor, float("inf")):
                continue
            costs[neighbor] = next_cost
            previous[neighbor] = current
            heapq.heappush(
                frontier,
                (next_cost + heuristic(neighbor), next_cost, neighbor),
            )
    return []


def _world_to_camera(point, camera_index):
    left, top, right, bottom = camera_bounds(camera_index)
    world_corners = np.float32([
        [left, top], [right, top], [right, bottom], [left, bottom]
    ])
    image_corners = np.float32([
        [35, 18], [FRAME_W - 30, 12], [FRAME_W - 14, FRAME_H - 20],
        [15, FRAME_H - 10],
    ])
    transform = cv2.getPerspectiveTransform(world_corners, image_corners)
    point_array = np.float32([[point]]).reshape(1, 1, 2)
    return cv2.perspectiveTransform(point_array, transform)[0, 0], transform


def _camera_static(camera_index):
    frame = np.full((FRAME_H, FRAME_W, 3), (237, 241, 238), dtype=np.uint8)
    left, top, right, bottom = camera_bounds(camera_index)
    _, transform = _world_to_camera((left, top), camera_index)

    def project(points):
        return cv2.perspectiveTransform(
            np.asarray(points, dtype=np.float32).reshape(-1, 1, 2), transform
        ).reshape(-1, 2)

    boundary = np.rint(project([
        (left, top), (right, top), (right, bottom), (left, bottom)
    ])).astype(np.int32)
    cv2.fillConvexPoly(frame, boundary, (249, 250, 247))
    cv2.polylines(frame, [boundary], True, (120, 139, 151), 2, cv2.LINE_AA)

    for grid_x in np.arange(math.ceil(left), right, 0.5):
        line = np.rint(project([(grid_x, top), (grid_x, bottom)])).astype(np.int32)
        cv2.line(frame, tuple(line[0]), tuple(line[1]), (227, 233, 232), 1)
    for grid_y in np.arange(math.ceil(top), bottom, 0.5):
        line = np.rint(project([(left, grid_y), (right, grid_y)])).astype(np.int32)
        cv2.line(frame, tuple(line[0]), tuple(line[1]), (227, 233, 232), 1)

    tag_centers = []
    tag_world = []
    for rack in RACKS:
        if rack["camera"] != camera_index:
            continue
        rack_corners = project([
            (rack["x"] - 0.43, rack["y"] - 0.38),
            (rack["x"] + 0.43, rack["y"] - 0.38),
            (rack["x"] + 0.43, rack["y"] + 0.38),
            (rack["x"] - 0.43, rack["y"] + 0.38),
        ])
        cv2.fillConvexPoly(frame, np.rint(rack_corners).astype(np.int32),
                           (207, 218, 222))
        cv2.polylines(frame, [np.rint(rack_corners).astype(np.int32)], True,
                      (112, 132, 145), 2, cv2.LINE_AA)
        cv2.putText(frame, rack["id"], tuple(np.rint(rack_corners[0]).astype(int)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (44, 58, 70), 1,
                    cv2.LINE_AA)

        marker = april_tag_texture(rack["tag"])
        half_marker = 0.20
        marker_world = [
            (rack["x"] - half_marker, rack["y"] - half_marker),
            (rack["x"] + half_marker, rack["y"] - half_marker),
            (rack["x"] + half_marker, rack["y"] + half_marker),
            (rack["x"] - half_marker, rack["y"] + half_marker),
        ]
        marker_image = project(marker_world)
        marker_transform = cv2.getPerspectiveTransform(
            np.float32([
                [0, 0], [marker.shape[1] - 1, 0],
                [marker.shape[1] - 1, marker.shape[0] - 1],
                [0, marker.shape[0] - 1],
            ]),
            marker_image.astype(np.float32),
        )
        warped_marker = cv2.warpPerspective(marker, marker_transform,
                                             (FRAME_W, FRAME_H))
        mask = cv2.warpPerspective(
            np.full(marker.shape, 255, dtype=np.uint8), marker_transform,
            (FRAME_W, FRAME_H),
        )
        frame[mask > 0] = cv2.cvtColor(warped_marker, cv2.COLOR_GRAY2BGR)[mask > 0]
        center = project([(rack["x"], rack["y"])])[0]
        tag_centers.append(center)
        tag_world.append((rack["x"], rack["y"]))

    destination = []
    for x, y in tag_world:
        destination.append([
            (x - left) * FRAME_W / (right - left),
            (y - top) * FRAME_H / (bottom - top),
        ])
    homography, _ = cv2.findHomography(
        np.asarray(tag_centers, dtype=np.float32),
        np.asarray(destination, dtype=np.float32),
    )
    if homography is None:
        raise RuntimeError(f"Unable to calculate homography for {CAMERA_NAMES[camera_index]}")
    rectified = cv2.warpPerspective(frame, homography, (FRAME_W, FRAME_H))

    for px, py in destination:
        center = (int(round(px)), int(round(py)))
        cv2.rectangle(rectified, (center[0] - 23, center[1] - 23),
                      (center[0] + 23, center[1] + 23), (30, 190, 80), 2)
    return frame, rectified, homography


def _qimage_from_bgr(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return QImage(
        rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0],
        QImage.Format.Format_RGB888,
    ).copy()


class WarehouseDisplay(QWidget):
    def __init__(self, window):
        super().__init__()
        self.window = window
        self.setMinimumSize(780, 560)

    def _screen(self, x, y, bounds):
        left, top, right, bottom = bounds
        return QPointF(
            left + x / WORLD_W * (right - left),
            top + y / WORLD_H * (bottom - top),
        )

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor(BG))
        if self.window.view_index == 0:
            self._draw_map(painter)
        elif self.window.view_index == 1:
            self._draw_rectified(painter)
        else:
            self._draw_security(painter)
        painter.end()

    def _draw_map(self, painter):
        bounds = QRectF(46, 26, self.width() - 92, self.height() - 82)
        world_bounds = (bounds.left(), bounds.top(), bounds.right(), bounds.bottom())
        painter.setPen(QPen(QColor("#AAB7C5"), 1.4))
        painter.setBrush(QColor("#FFFFFF"))
        painter.drawRoundedRect(bounds, 6, 6)

        overlap = QRectF(
            bounds.left() + bounds.width() * (6 - OVERLAP_X) / WORLD_W,
            bounds.top() + bounds.height() * (4 - OVERLAP_Y) / WORLD_H,
            bounds.width() * (2 * OVERLAP_X) / WORLD_W,
            bounds.height() * (2 * OVERLAP_Y) / WORLD_H,
        )
        painter.fillRect(overlap, QColor(245, 158, 11, 42))
        painter.setPen(QPen(QColor("#F59E0B"), 1, Qt.PenStyle.DashLine))
        painter.drawRect(overlap)

        for lane_x in X_LANES:
            a, b = self._screen(lane_x, 0, world_bounds), self._screen(lane_x, WORLD_H, world_bounds)
            painter.setPen(QPen(QColor("#D8E1E8"), 1, Qt.PenStyle.DotLine))
            painter.drawLine(a, b)
        for lane_y in Y_LANES:
            a, b = self._screen(0, lane_y, world_bounds), self._screen(WORLD_W, lane_y, world_bounds)
            painter.drawLine(a, b)

        for camera_index in range(4):
            left, top, right, bottom = camera_bounds(camera_index)
            top_left = self._screen(left, top, world_bounds)
            bottom_right = self._screen(right, bottom, world_bounds)
            zone = QRectF(top_left, bottom_right)
            pen = QPen(QColor(CAMERA_COLORS[camera_index]), 1.4, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(zone)
            painter.setFont(QFont("Noto Sans", 8, QFont.Weight.Bold))
            painter.setPen(QColor(CAMERA_COLORS[camera_index]))
            label = QRectF(zone.right() - 72, zone.top() + 4, 66, 14)
            painter.drawText(label, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                             CAMERA_NAMES[camera_index])

        self._draw_dispatch_cabin(painter, world_bounds)
        for rack in RACKS:
            center = self._screen(rack["x"], rack["y"], world_bounds)
            width = bounds.width() * 0.86 / WORLD_W
            height = bounds.height() * 0.76 / WORLD_H
            rect = QRectF(center.x() - width / 2, center.y() - height / 2, width, height)
            painter.setPen(QPen(QColor("#64748B"), 1.2))
            painter.setBrush(QColor("#DCE5E9"))
            painter.drawRoundedRect(rect, 5, 5)
            tag_size = min(31.0, height * 0.55)
            painter.drawImage(QRectF(center.x() - tag_size / 2,
                                     center.y() - tag_size / 2,
                                     tag_size, tag_size), tag_qimage(rack["tag"]))
            painter.setPen(QColor("#334155"))
            painter.setFont(QFont("Noto Sans", 7, QFont.Weight.Bold))
            painter.drawText(QRectF(rect.left() - 14, rect.top() - 19,
                                    rect.width() + 28, 16),
                             Qt.AlignmentFlag.AlignCenter, rack["id"])
            painter.setFont(QFont("Noto Sans", 6))
            painter.drawText(QRectF(rect.left() - 18, rect.bottom() + 2,
                                    rect.width() + 36, 13),
                             Qt.AlignmentFlag.AlignCenter, rack["name"])
            painter.setFont(QFont("Noto Sans", 6, QFont.Weight.DemiBold))
            painter.drawText(QRectF(rect.left(), rect.bottom() - 13,
                                    rect.width(), 11),
                             Qt.AlignmentFlag.AlignCenter, "TAG %02d · Z=2m" % rack["tag"])

        self._draw_route_and_rover(painter, world_bounds)
        painter.setPen(QColor("#475569"))
        painter.setFont(QFont("Noto Sans", 8))
        painter.drawText(QRectF(bounds.left(), bounds.bottom() + 10, 290, 20),
                         "12.0 m × 8.0 m   |   Rack-mounted AprilTag 36h11   |   Z = 2.0 m")
        painter.drawText(QRectF(bounds.right() - 240, bounds.bottom() + 10, 240, 20),
                         Qt.AlignmentFlag.AlignRight,
                         "Active camera: " + self.window.active_camera_label())

    def _draw_dispatch_cabin(self, painter, bounds):
        top_left = self._screen(CABIN_LEFT, CABIN_TOP, bounds)
        bottom_right = self._screen(
            CABIN_LEFT + CABIN_WIDTH, CABIN_TOP + CABIN_HEIGHT, bounds
        )
        cabin = QRectF(top_left, bottom_right)
        painter.setPen(QPen(QColor("#0F766E"), 2.2))
        painter.setBrush(QColor("#E2F3EC"))
        painter.drawRoundedRect(cabin, 4, 4)

        header = QRectF(cabin.left() + 2, cabin.top() + 2, cabin.width() - 4, 13)
        painter.setPen(QColor("#14532D"))
        painter.setFont(QFont("Noto Sans", 6, QFont.Weight.Bold))
        painter.drawText(
            header, Qt.AlignmentFlag.AlignCenter, "DISPATCH CABIN (ORIGIN)"
        )
        painter.setPen(QPen(QColor("#94A3B8"), 0.8))
        painter.drawLine(
            QPointF(cabin.left() + 5, header.bottom() + 1),
            QPointF(cabin.right() - 5, header.bottom() + 1),
        )

        counter = QRectF(cabin.left() + 3, header.bottom() + 2, cabin.width() - 6, 12)
        painter.setPen(QColor("#334155"))
        painter.setFont(QFont("Noto Sans", 6, QFont.Weight.DemiBold))
        painter.drawText(
            counter,
            Qt.AlignmentFlag.AlignCenter,
            f"Dispatched: {self.window.dispatched_boxes} boxes",
        )

        row_count = 3 if cabin.height() >= 62 else 2
        carton_count = min(self.window.dispatched_boxes, 6 * row_count)
        carton_width, carton_height = 9.0, 7.0
        spacing_x, spacing_y = 3.0, 2.0
        first_x = cabin.center().x() - (6 * carton_width + 5 * spacing_x) / 2
        first_y = counter.bottom() + 3
        painter.setFont(QFont("Noto Sans", 5))
        for index in range(carton_count):
            col, row = index % 6, index // 6
            carton = QRectF(
                first_x + col * (carton_width + spacing_x),
                first_y + row * (carton_height + spacing_y),
                carton_width,
                carton_height,
            )
            painter.setPen(QPen(QColor("#8B5E34"), 0.8))
            painter.setBrush(QColor("#D6B38A"))
            painter.drawRect(carton)
            painter.drawLine(carton.center().x(), carton.top(),
                             carton.center().x(), carton.bottom())

        doorway_width = cabin.width() * 0.34
        door_left = cabin.center().x() - doorway_width / 2
        door_right = cabin.center().x() + doorway_width / 2
        painter.setPen(QPen(QColor("#E2F3EC"), 4))
        painter.drawLine(
            QPointF(door_left, cabin.bottom()),
            QPointF(door_right, cabin.bottom()),
        )
        painter.setPen(QPen(QColor("#0F766E"), 1.6))
        painter.drawLine(
            QPointF(door_left, cabin.bottom() - 1),
            QPointF(door_left, cabin.bottom() + 3),
        )
        painter.drawLine(
            QPointF(door_right, cabin.bottom() - 1),
            QPointF(door_right, cabin.bottom() + 3),
        )

    def _draw_route_and_rover(self, painter, bounds):
        path = self.window.route
        if len(path) > self.window.route_index:
            points = [self._screen(self.window.x, self.window.y, bounds)]
            points.extend(self._screen(x, y, bounds)
                          for x, y in path[self.window.route_index:])
            pen = QPen(QColor("#3B82F6"), 2.5, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            for first, second in zip(points, points[1:]):
                painter.drawLine(first, second)
        if len(self.window.trail) > 1:
            painter.setPen(QPen(QColor("#10B981"), 3))
            points = [self._screen(x, y, bounds) for x, y in self.window.trail]
            for first, second in zip(points, points[1:]):
                painter.drawLine(first, second)

        rover = self._screen(self.window.x, self.window.y, bounds)
        painter.save()
        painter.translate(rover)
        painter.rotate(self.window.heading)
        painter.setPen(QPen(QColor("#1D4ED8"), 1.5))
        painter.setBrush(QColor("#3B82F6"))
        painter.drawRoundedRect(QRectF(-12, -9, 24, 18), 4, 4)
        painter.setPen(QPen(QColor("#FFFFFF"), 2))
        painter.drawLine(QPointF(0, 0), QPointF(9, 0))
        painter.restore()
        painter.setPen(QColor("#1E3A8A"))
        painter.setFont(QFont("Noto Sans", 8, QFont.Weight.Bold))
        badge_x, badge_y = rover.x() + 13, rover.y() - 21
        cabin_left = self._screen(CABIN_LEFT, CABIN_TOP, bounds).x()
        cabin_top = self._screen(CABIN_LEFT, CABIN_TOP, bounds).y()
        cabin_right = self._screen(
            CABIN_LEFT + CABIN_WIDTH, CABIN_TOP, bounds
        ).x()
        cabin_bottom = self._screen(
            CABIN_LEFT, CABIN_TOP + CABIN_HEIGHT, bounds
        ).y()
        if (cabin_left <= rover.x() <= cabin_right
                and cabin_top <= rover.y() <= cabin_bottom):
            badge_x = cabin_right + 8
            badge_y = cabin_top + 20
        painter.drawText(
            QRectF(badge_x, badge_y, 100, 19),
            f"{self.window.carried_boxes} BOXES",
        )

    def _draw_rectified(self, painter):
        camera_index = self.window.selected_camera
        image = self.window.display_frames[camera_index]
        self._draw_camera_image(painter, image, self.rect().adjusted(20, 42, -20, -35))
        self._draw_camera_badge(painter, camera_index, 22, 16)

    def _draw_security(self, painter):
        margin, gap = 14, 12
        tile_width = (self.width() - 2 * margin - gap) / 2
        tile_height = (self.height() - 2 * margin - gap) / 2
        for camera_index in range(4):
            col, row = camera_index % 2, camera_index // 2
            x = margin + col * (tile_width + gap)
            y = margin + row * (tile_height + gap)
            rect = QRectF(x, y, tile_width, tile_height)
            painter.setPen(QPen(QColor("#CBD5E1"), 1))
            painter.setBrush(QColor("#FFFFFF"))
            painter.drawRoundedRect(rect, 6, 6)
            header = QRectF(x + 7, y + 5, tile_width - 14, 22)
            self._draw_camera_badge(painter, camera_index, int(x + 9), int(y + 7), small=True)
            status = "OFFLINE" if camera_index in self.window.camera_faults else "ONLINE  /  HOMOGRAPHY LOCKED"
            painter.setPen(QColor("#DC2626" if camera_index in self.window.camera_faults else "#15803D"))
            painter.setFont(QFont("Noto Sans", 7, QFont.Weight.Bold))
            painter.drawText(header, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                             status)
            image_rect = rect.adjusted(7, 31, -7, -22)
            self._draw_camera_image(painter, self.window.display_frames[camera_index], image_rect)
            painter.setPen(QColor("#475569"))
            painter.setFont(QFont("Noto Sans", 7))
            painter.drawText(QRectF(x + 9, rect.bottom() - 17, tile_width - 18, 14),
                             f"ACTIVE ROVER ZONE: {self.window.active_camera_label()}  ·  "
                             f"{datetime.now().strftime('%H:%M:%S')}")

    def _draw_camera_badge(self, painter, camera_index, x, y, small=False):
        name = CAMERA_NAMES[camera_index]
        title = name + " (Rectified)" if self.window.view_index == 1 else name
        painter.setPen(QColor("#FFFFFF"))
        painter.setFont(QFont("Noto Sans", 10 if not small else 8, QFont.Weight.Bold))
        painter.drawText(x, y + (16 if not small else 12), title)
        if camera_index in self.window.camera_faults:
            painter.setPen(QColor("#DC2626"))
            painter.drawText(x + 150, y + 14, "CAMERA FAULT")

    @staticmethod
    def _draw_camera_image(painter, image, target):
        if image is None:
            return
        pixmap = QPixmap.fromImage(image).scaled(
            int(target.width()), int(target.height()),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        painter.drawPixmap(
            int(target.left() + (target.width() - pixmap.width()) / 2),
            int(target.top() + (target.height() - pixmap.height()) / 2),
            pixmap,
        )


class InvoiceDialog(QDialog):
    def __init__(self, parent, invoice):
        super().__init__(parent)
        self.invoice = invoice
        self.setWindowTitle("Shriram Namkeen — Dispatch Receipt")
        self.resize(900, 450)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("SHRIRAM NAMKEEN — AUTOMATED WAREHOUSE DISPATCH BOM"))
        details = QLabel(
            f"Order ID: {invoice['order_id']}    Timestamp: {invoice['timestamp']}    "
            f"Distance: {invoice['distance']:.2f} m    "
            f"Fulfillment: {invoice['duration']:.2f} s"
        )
        layout.addWidget(details)
        table = QTableWidget(len(invoice["items"]), 5)
        table.setHorizontalHeaderLabels([
            "Rack ID", "Item Name (HSN 2106)", "Qty (Boxes)",
            "Unit Price (₹)", "Line Total (₹)",
        ])
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        for row, item in enumerate(invoice["items"]):
            values = (
                item["rack"], f"{item['name']} (2106)", str(item["qty"]),
                f"₹{item['price']:,}", f"₹{item['line_total']:,}",
            )
            for col, value in enumerate(values):
                table.setItem(row, col, QTableWidgetItem(value))
        layout.addWidget(table)
        layout.addWidget(QLabel(
            f"Subtotal: ₹{invoice['subtotal']:,}    GST @ 12%: ₹{invoice['gst']:,}    "
            f"Grand Total: ₹{invoice['grand_total']:,}"
        ))
        export = QPushButton("Export BOM CSV")
        export.clicked.connect(lambda: parent.export_invoice(invoice))
        layout.addWidget(export)


class ShriramWarehouseWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Shriram Namkeen | Commercial Warehouse Digital Twin")
        self.resize(1680, 1020)
        self.setStyleSheet("""
            QMainWindow, QWidget { background: #F1F5F9; color: #263548;
                font-family: "Noto Sans", "Segoe UI", sans-serif; font-size: 9pt; }
            QGroupBox { background: #FFFFFF; border: 1px solid #D7E0E9;
                border-radius: 8px; margin-top: 12px; padding: 12px 10px 10px;
                font-weight: 700; color: #334155; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px;
                padding: 0 5px; background: #FFFFFF; color: #64748B; }
            QLabel { background: transparent; color: #334155; }
            QPushButton, QComboBox, QSpinBox { background: #FFFFFF;
                border: 1px solid #CBD5E1; border-radius: 5px; padding: 6px 8px; }
            QPushButton:hover { background: #EFF6FF; border-color: #93C5FD; }
            QPushButton#primary { background: #2563EB; color: white;
                font-weight: 700; border-color: #2563EB; }
            QTableWidget { background: white; alternate-background-color: #F8FAFC;
                gridline-color: #E2E8F0; border: 1px solid #D7E0E9;
                border-radius: 5px; font-size: 8pt; }
            QHeaderView::section { background: #EAF0F6; color: #475569;
                border: 0; padding: 4px; font-size: 8pt; font-weight: 700; }
            QTabWidget::pane { border: 1px solid #D7E0E9; background: white; }
        """)
        self.order = {}
        self.route = []
        self.route_index = 0
        self.route_stops = {}
        self.x, self.y = ORIGIN
        self.heading = 0.0
        self.carried_boxes = 0
        self.dispatched_boxes = 0
        self.trail = [ORIGIN]
        self.mission_active = False
        self.paused = False
        self.load_until = 0.0
        self.start_time = 0.0
        self.total_distance = 0.0
        self.obstacle_edge = None
        self.camera_faults = set()
        self.view_index = 0
        self.selected_camera = 0
        self.camera_static = []
        self.display_frames = [None] * 4
        self.homographies = []
        for camera_index in range(4):
            raw, rectified, homography = _camera_static(camera_index)
            self.camera_static.append(raw)
            self.homographies.append(homography)
            self.display_frames[camera_index] = _qimage_from_bgr(rectified)
        self._last_frame_time = time.monotonic()
        self._last_animation = self._last_frame_time
        self._build_ui()
        self.animation_timer = QTimer(self)
        self.animation_timer.timeout.connect(self.animate)
        self.animation_timer.start(25)
        self.frame_timer = QTimer(self)
        self.frame_timer.timeout.connect(self.refresh_camera_frames)
        self.frame_timer.start(150)
        self.refresh_camera_frames()

    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(12, 10, 12, 12)
        header = QHBoxLayout()
        title = QLabel("SHRIRAM NAMKEEN  /  COMMERCIAL WAREHOUSE DIGITAL TWIN")
        title.setStyleSheet("font-size: 15pt; font-weight: 800; color: #1E293B;")
        header.addWidget(title)
        header.addStretch()
        self.pose_label = QLabel()
        self.pose_label.setStyleSheet("font-weight: 700; color: #1E3A8A;")
        header.addWidget(self.pose_label)
        layout.addLayout(header)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        toolbar = QHBoxLayout()
        toolbar.addWidget(QLabel("VIEW"))
        self.view_switcher = QComboBox()
        self.view_switcher.addItems([
            "Combined Stitched Warehouse Map (Digital Twin)",
            "CAM-01 (Rectified)", "CAM-02 (Rectified)",
            "CAM-03 (Rectified)", "CAM-04 (Rectified)",
            "CCTV Security & Surveillance (2×2)",
        ])
        self.view_switcher.currentIndexChanged.connect(self.change_view)
        toolbar.addWidget(self.view_switcher)
        toolbar.addStretch()
        left_layout.addLayout(toolbar)
        self.display = WarehouseDisplay(self)
        left_layout.addWidget(self.display, 1)
        splitter.addWidget(left)

        right = QWidget()
        right.setMinimumWidth(470)
        right.setMaximumWidth(590)
        right_layout = QVBoxLayout(right)
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_order_tab(), "Order & Stock")
        self.tabs.addTab(self._build_routing_tab(), "Autonomous Picking")
        self.tabs.addTab(self._build_bom_tab(), "BOM / Invoice")
        right_layout.addWidget(self.tabs)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        layout.addWidget(splitter, 1)

    def _build_order_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        builder = QGroupBox("CUSTOMER ORDER BUILDER")
        builder_layout = QVBoxLayout(builder)
        form = QFormLayout()
        self.product_select = QComboBox()
        for rack in RACKS:
            self.product_select.addItem(
                f"{rack['name']} — ₹{rack['price']:,}/box", rack["id"]
            )
        form.addRow("Product", self.product_select)
        self.quantity = QSpinBox()
        self.quantity.setRange(1, 999)
        self.quantity.setValue(1)
        form.addRow("Quantity (boxes)", self.quantity)
        builder_layout.addLayout(form)
        buttons = QHBoxLayout()
        add = QPushButton("Add to Order")
        add.clicked.connect(self.add_to_order)
        dispatch = QPushButton("Dispatch Order")
        dispatch.setObjectName("primary")
        dispatch.clicked.connect(self.dispatch_order)
        buttons.addWidget(add)
        buttons.addWidget(dispatch)
        builder_layout.addLayout(buttons)
        layout.addWidget(builder)

        self.order_table = QTableWidget(0, 4)
        self.order_table.setHorizontalHeaderLabels(["Rack", "Item", "Qty", "₹ / box"])
        self.order_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.order_table.setMaximumHeight(205)
        layout.addWidget(self.order_table)
        remove = QPushButton("Remove Selected Order Line")
        remove.clicked.connect(self.remove_order_line)
        layout.addWidget(remove)

        stock_group = QGroupBox("INVENTORY — HSN 2106")
        stock_layout = QVBoxLayout(stock_group)
        self.stock_table = QTableWidget(16, 4)
        self.stock_table.setHorizontalHeaderLabels(
            ["Rack", "Namkeen (HSN)", "Stock", "₹ / box"]
        )
        self.stock_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.stock_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.stock_table.setAlternatingRowColors(True)
        stock_layout.addWidget(self.stock_table)
        restock = QPushButton("Restock All Racks (20 boxes each)")
        restock.clicked.connect(self.restock_all)
        stock_layout.addWidget(restock)
        layout.addWidget(stock_group, 1)
        self._refresh_order_table()
        self._refresh_stock_table()
        return widget

    def _build_routing_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        group = QGroupBox("AUTONOMOUS MULTI-RACK FULFILLMENT")
        form = QFormLayout(group)
        self.route_status = QLabel("Waiting for customer order.")
        self.route_status.setWordWrap(True)
        form.addRow("Mission", self.route_status)
        self.active_camera_status = QLabel()
        form.addRow("Camera handoff", self.active_camera_status)
        self.carry_status = QLabel("0 boxes")
        form.addRow("Rover load", self.carry_status)
        layout.addWidget(group)

        controls = QHBoxLayout()
        self.pause_button = QPushButton("Pause Rover")
        self.pause_button.clicked.connect(self.toggle_pause)
        controls.addWidget(self.pause_button)
        layout.addLayout(controls)

        surveillance = QGroupBox("SURVEILLANCE / AISLE SAFETY")
        safety_layout = QVBoxLayout(surveillance)
        self.aisle_select = QComboBox()
        self.obstruction_edges = [
            ((3.3, 4.0), (6.0, 4.0)),
            ((6.0, 2.4), (6.0, 4.0)),
            ((6.0, 4.0), (8.7, 4.0)),
        ]
        for edge in self.obstruction_edges:
            a, b = edge
            self.aisle_select.addItem(
                f"Aisle span ({a[0]:g},{a[1]:g}) → ({b[0]:g},{b[1]:g})", edge
            )
        obstacle = QPushButton("Simulate Intruder / Aisle Obstruction")
        obstacle.clicked.connect(self.toggle_obstacle)
        safety_layout.addWidget(self.aisle_select)
        safety_layout.addWidget(obstacle)
        fault_row = QHBoxLayout()
        self.fault_camera_select = QComboBox()
        self.fault_camera_select.addItems(CAMERA_NAMES)
        fault_row.addWidget(self.fault_camera_select)
        fault = QPushButton("Toggle Camera Fault")
        fault.clicked.connect(self.toggle_camera_fault)
        fault_row.addWidget(fault)
        safety_layout.addLayout(fault_row)
        layout.addWidget(surveillance)
        layout.addStretch()
        return widget

    def _build_bom_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.addWidget(QLabel(
            "SHRIRAM NAMKEEN — AUTOMATED WAREHOUSE DISPATCH BOM"
        ))
        self.invoice_details = QLabel("No completed dispatch yet.")
        self.invoice_details.setWordWrap(True)
        layout.addWidget(self.invoice_details)
        self.bom_table = QTableWidget(0, 5)
        self.bom_table.setHorizontalHeaderLabels([
            "Rack ID", "Item Name (HSN 2106)", "Qty (Boxes)",
            "Unit Price (₹)", "Line Total (₹)",
        ])
        self.bom_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        layout.addWidget(self.bom_table, 1)
        self.invoice_totals = QLabel("Subtotal: ₹0  |  GST @ 12%: ₹0  |  Grand Total: ₹0")
        layout.addWidget(self.invoice_totals)
        export = QPushButton("Export BOM CSV")
        export.clicked.connect(self.export_latest_invoice)
        layout.addWidget(export)
        return widget

    def change_view(self, index):
        self.view_index = index
        if 1 <= index <= 4:
            self.selected_camera = index - 1
        self.display.update()

    def _rack(self, rack_id):
        return next(rack for rack in RACKS if rack["id"] == rack_id)

    def add_to_order(self):
        rack = self._rack(self.product_select.currentData())
        requested = self.order.get(rack["id"], 0) + self.quantity.value()
        if requested > rack["stock"]:
            QMessageBox.warning(
                self, "Insufficient stock",
                f"{rack['name']} has {rack['stock']} boxes available.",
            )
            return
        self.order[rack["id"]] = requested
        self._refresh_order_table()

    def remove_order_line(self):
        row = self.order_table.currentRow()
        if row < 0:
            return
        rack_id = self.order_table.item(row, 0).text()
        self.order.pop(rack_id, None)
        self._refresh_order_table()

    def _refresh_order_table(self):
        self.order_table.setRowCount(len(self.order))
        for row, (rack_id, quantity) in enumerate(self.order.items()):
            rack = self._rack(rack_id)
            values = (rack_id, rack["name"], str(quantity), f"₹{rack['price']:,}")
            for col, value in enumerate(values):
                self.order_table.setItem(row, col, QTableWidgetItem(value))

    def _refresh_stock_table(self):
        for row, rack in enumerate(RACKS):
            values = (rack["id"], f"{rack['name']} ({rack['hsn']})", str(rack["stock"]),
                      f"₹{rack['price']:,}")
            for col, value in enumerate(values):
                self.stock_table.setItem(row, col, QTableWidgetItem(value))

    def restock_all(self):
        for rack in RACKS:
            rack["stock"] = 20
        self._refresh_stock_table()

    def _rack_bay(self, rack_id):
        rack = self._rack(rack_id)
        bay = (
            min(X_LANES, key=lambda lane: abs(lane - rack["x"])),
            min(Y_LANES, key=lambda lane: abs(lane - rack["y"])),
        )
        if bay == ORIGIN:
            return min(
                ((X_LANES[0], Y_LANES[1]), (X_LANES[1], Y_LANES[0])),
                key=lambda point: abs(point[0] - rack["x"]) + abs(point[1] - rack["y"]),
            )
        return bay

    def _optimized_order(self, rack_ids):
        """Find the minimum-distance pick permutation on the aisle graph."""
        rack_ids = list(rack_ids)
        count = len(rack_ids)
        if count < 2:
            return rack_ids
        blocked = (self.obstacle_edge,) if self.obstacle_edge else ()
        points = [ORIGIN, *(self._rack_bay(rack_id) for rack_id in rack_ids)]
        distances = np.full((count + 1, count + 1), np.inf, dtype=np.float64)
        for first in range(count + 1):
            for second in range(count + 1):
                if first == second:
                    distances[first, second] = 0.0
                    continue
                route = aisle_route(points[first], points[second], blocked)
                if route:
                    distances[first, second] = sum(
                        abs(b[0] - a[0]) + abs(b[1] - a[1])
                        for a, b in zip(route, route[1:])
                    )

        state_count = 1 << count
        costs = np.full((state_count, count), np.inf, dtype=np.float64)
        parent = np.full((state_count, count), -1, dtype=np.int8)
        for rack_index in range(count):
            costs[1 << rack_index, rack_index] = distances[0, rack_index + 1]

        for mask in range(1, state_count):
            for last in range(count):
                current_cost = costs[mask, last]
                if not mask & (1 << last) or not np.isfinite(current_cost):
                    continue
                for next_rack in range(count):
                    bit = 1 << next_rack
                    if mask & bit:
                        continue
                    next_mask = mask | bit
                    candidate = current_cost + distances[last + 1, next_rack + 1]
                    if candidate < costs[next_mask, next_rack]:
                        costs[next_mask, next_rack] = candidate
                        parent[next_mask, next_rack] = last

        full_mask = state_count - 1
        final_costs = costs[full_mask] + distances[1:, 0]
        last = int(np.argmin(final_costs))
        if not np.isfinite(final_costs[last]):
            raise ValueError("No collision-free aisle route reaches all ordered racks.")
        reverse_order = []
        mask = full_mask
        while last >= 0:
            reverse_order.append(rack_ids[last])
            previous = int(parent[mask, last])
            mask ^= 1 << last
            last = previous
        return list(reversed(reverse_order))

    def dispatch_order(self):
        if self.mission_active:
            QMessageBox.information(self, "Mission active", "The rover is already fulfilling an order.")
            return
        if not self.order:
            QMessageBox.warning(self, "Empty order", "Add at least one product before dispatch.")
            return
        for rack_id, quantity in self.order.items():
            if quantity > self._rack(rack_id)["stock"]:
                QMessageBox.warning(
                    self, "Insufficient stock",
                    f"{rack_id} has insufficient stock for this order.",
                )
                return
        try:
            ordered_ids = self._optimized_order(list(self.order))
            self._install_order_route(ordered_ids)
        except ValueError as exc:
            QMessageBox.warning(self, "Route unavailable", str(exc))

    def _install_order_route(self, ordered_ids):
        blocked = (self.obstacle_edge,) if self.obstacle_edge else ()
        current = (self.x, self.y)
        self.route = [current]
        self.route_stops = {}
        for rack_id in ordered_ids:
            bay = self._rack_bay(rack_id)
            leg = aisle_route(current, bay, blocked)
            if not leg:
                raise ValueError(f"No route found to {rack_id}.")
            self.route.extend(leg[1:])
            if len(leg) == 1:
                self.route.append(bay)
            self.route_stops[len(self.route) - 1] = (rack_id, self.order[rack_id])
            current = bay
        final_leg = aisle_route(current, ORIGIN, blocked)
        if not final_leg:
            raise ValueError("No safe return route to the dispatch bay.")
        self.route.extend(final_leg[1:])
        self.route_index = 1
        self.mission_active = True
        self.paused = False
        self.start_time = time.monotonic()
        self.total_distance = 0.0
        self.carried_boxes = 0
        self.trail = [(self.x, self.y)]
        self.pause_button.setText("Pause Rover")
        self.route_status.setText(
            "Picking sequence: " + " → ".join(ordered_ids) + " → DISPATCH ORIGIN"
        )
        self.tabs.setCurrentIndex(1)

    def toggle_pause(self):
        if not self.mission_active:
            return
        self.paused = not self.paused
        self.pause_button.setText("Resume Rover" if self.paused else "Pause Rover")

    def toggle_obstacle(self):
        selected = self.aisle_select.currentData()
        self.obstacle_edge = None if self.obstacle_edge == selected else selected
        if self.obstacle_edge and self.mission_active:
            self._reroute_remaining()
        self.refresh_camera_frames()
        self.display.update()

    def _reroute_remaining(self):
        remaining = [
            rack_id for index, (rack_id, _qty) in sorted(self.route_stops.items())
            if index >= self.route_index
        ]
        if not remaining:
            return
        current = (self.x, self.y)
        blocked = (self.obstacle_edge,) if self.obstacle_edge else ()
        route = [current]
        stops = {}
        for rack_id in remaining:
            bay = self._rack_bay(rack_id)
            leg = aisle_route(current, bay, blocked)
            if not leg:
                self.paused = True
                self.route_status.setText("Obstacle alert: no safe route; rover paused.")
                return
            route.extend(leg[1:])
            if len(leg) == 1:
                route.append(bay)
            stops[len(route) - 1] = (rack_id, self.order[rack_id])
            current = bay
        leg = aisle_route(current, ORIGIN, blocked)
        if not leg:
            self.paused = True
            self.route_status.setText("Obstacle alert: no safe return; rover paused.")
            return
        route.extend(leg[1:])
        self.route, self.route_stops, self.route_index = route, stops, 1
        self.route_status.setText("Obstacle detected — route dynamically recalculated.")

    def toggle_camera_fault(self):
        camera_index = self.fault_camera_select.currentIndex()
        if camera_index in self.camera_faults:
            self.camera_faults.remove(camera_index)
        else:
            self.camera_faults.add(camera_index)
        self.display.update()

    def _cameras_covering(self, point):
        return [
            index for index in range(4)
            if (lambda b: b[0] <= point[0] <= b[2] and b[1] <= point[1] <= b[3])(
                camera_bounds(index)
            )
        ]

    def _primary_camera(self):
        return (0 if self.y < 4 else 2) + (0 if self.x < 6 else 1)

    def active_camera_label(self):
        candidates = self._cameras_covering((self.x, self.y))
        primary = self._primary_camera()
        if primary in candidates and primary not in self.camera_faults:
            active = primary
        else:
            active = next((index for index in candidates
                           if index not in self.camera_faults), None)
        if active is None:
            return "NO CAMERA"
        overlap = len([index for index in candidates if index not in self.camera_faults]) > 1
        return CAMERA_NAMES[active] + (" · HANDOFF" if overlap else "")

    def refresh_camera_frames(self):
        now = time.monotonic()
        for camera_index in range(4):
            if camera_index in self.camera_faults:
                frame = np.full((FRAME_H, FRAME_W, 3), (34, 39, 48), dtype=np.uint8)
                cv2.putText(frame, f"{CAMERA_NAMES[camera_index]}  CAMERA OFFLINE",
                            (90, FRAME_H // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                            (80, 80, 245), 2, cv2.LINE_AA)
                self.display_frames[camera_index] = _qimage_from_bgr(frame)
                continue
            raw = self.camera_static[camera_index].copy()
            point, transform = _world_to_camera((self.x, self.y), camera_index)
            left, top, right, bottom = camera_bounds(camera_index)
            if left <= self.x <= right and top <= self.y <= bottom:
                px, py = np.rint(point).astype(int)
                cv2.circle(raw, (px, py), 12, (50, 130, 245), -1, cv2.LINE_AA)
                cv2.circle(raw, (px, py), 15, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(raw, f"ROVER {self.carried_boxes} BOXES",
                            (px + 17, py - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.46,
                            (40, 88, 188), 1, cv2.LINE_AA)

            if self.obstacle_edge:
                midpoint = (
                    (self.obstacle_edge[0][0] + self.obstacle_edge[1][0]) / 2,
                    (self.obstacle_edge[0][1] + self.obstacle_edge[1][1]) / 2,
                )
                if left <= midpoint[0] <= right and top <= midpoint[1] <= bottom:
                    obstacle_point, _ = _world_to_camera(midpoint, camera_index)
                    ox, oy = np.rint(obstacle_point).astype(int)
                    cv2.rectangle(raw, (ox - 16, oy - 16), (ox + 16, oy + 16),
                                  (20, 20, 235), -1)
                    cv2.putText(raw, "INTRUDER", (ox - 36, oy - 21),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

            rectified = cv2.warpPerspective(
                raw, self.homographies[camera_index], (FRAME_W, FRAME_H)
            )
            if self.obstacle_edge:
                midpoint = (
                    (self.obstacle_edge[0][0] + self.obstacle_edge[1][0]) / 2,
                    (self.obstacle_edge[0][1] + self.obstacle_edge[1][1]) / 2,
                )
                if left <= midpoint[0] <= right and top <= midpoint[1] <= bottom:
                    if int(now * 3) % 2:
                        cv2.rectangle(rectified, (0, 0), (FRAME_W - 1, 52),
                                      (0, 0, 210), -1)
                        cv2.putText(rectified, "INTRUSION / OBSTACLE ALERT",
                                    (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                                    (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(rectified, datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        (FRAME_W - 212, FRAME_H - 12), cv2.FONT_HERSHEY_SIMPLEX,
                        0.42, (65, 75, 85), 1, cv2.LINE_AA)
            self.display_frames[camera_index] = _qimage_from_bgr(rectified)
        self.pose_label.setText(
            f"Pose: X {self.x:.2f} m  Y {self.y:.2f} m  θ {self.heading:.1f}°"
        )
        self.carry_status.setText(f"{self.carried_boxes} boxes carried")
        self.active_camera_status.setText(self.active_camera_label())
        self.display.update()

    def animate(self):
        now = time.monotonic()
        dt = min(now - self._last_animation, 0.08)
        self._last_animation = now
        if self.mission_active and not self.paused:
            if now < self.load_until:
                return
            if self.route_index >= len(self.route):
                self._complete_order()
                return
            target_x, target_y = self.route[self.route_index]
            dx, dy = target_x - self.x, target_y - self.y
            distance = math.hypot(dx, dy)
            if distance < 1e-4:
                self.x, self.y = target_x, target_y
                self._arrive_at_waypoint(now)
                return
            self.heading = math.degrees(math.atan2(dy, dx))
            step = min(distance, 1.25 * dt)
            move_x, move_y = dx / distance * step, dy / distance * step
            self.x += move_x
            self.y += move_y
            self.total_distance += step
            if not self.trail or math.hypot(
                self.x - self.trail[-1][0], self.y - self.trail[-1][1]
            ) >= 0.08:
                self.trail.append((self.x, self.y))
            if step >= distance - 1e-4:
                self.x, self.y = target_x, target_y
                self._arrive_at_waypoint(now)
            self.display.update()
        elif self.mission_active and self.paused:
            self.display.update()

    def _arrive_at_waypoint(self, now):
        completed_index = self.route_index
        self.route_index += 1
        stop = self.route_stops.get(completed_index)
        if stop:
            rack_id, quantity = stop
            rack = self._rack(rack_id)
            rack["stock"] -= quantity
            self.carried_boxes += quantity
            self._refresh_stock_table()
            self.load_until = now + 1.0
            self.route_status.setText(f"Loading {quantity} box(es) of {rack['name']} at {rack_id}…")

    def _complete_order(self):
        self.mission_active = False
        self.x, self.y = ORIGIN
        self.dispatched_boxes += self.carried_boxes
        items = []
        for rack_id, quantity in self.order.items():
            rack = self._rack(rack_id)
            items.append({
                "rack": rack_id, "name": rack["name"], "qty": quantity,
                "price": rack["price"], "line_total": quantity * rack["price"],
            })
        subtotal = sum(item["line_total"] for item in items)
        gst = round(subtotal * 0.12, 2)
        invoice = {
            "order_id": datetime.now().strftime("SHR-%Y%m%d-%H%M%S"),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "distance": self.total_distance,
            "duration": time.monotonic() - self.start_time,
            "items": items,
            "subtotal": subtotal,
            "gst": gst,
            "grand_total": subtotal + gst,
        }
        self.latest_invoice = invoice
        self._populate_invoice(invoice)
        self.route_status.setText("Order delivered and unloaded at dispatch origin.")
        self.carried_boxes = 0
        self.order.clear()
        self._refresh_order_table()
        self.tabs.setCurrentIndex(2)
        self.refresh_camera_frames()
        dialog = InvoiceDialog(self, invoice)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.show()

    def _populate_invoice(self, invoice):
        self.bom_table.setRowCount(len(invoice["items"]))
        for row, item in enumerate(invoice["items"]):
            values = (
                item["rack"], f"{item['name']} (HSN 2106)", str(item["qty"]),
                f"₹{item['price']:,}", f"₹{item['line_total']:,}",
            )
            for col, value in enumerate(values):
                self.bom_table.setItem(row, col, QTableWidgetItem(value))
        self.invoice_details.setText(
            f"Order ID: {invoice['order_id']}  |  Timestamp: {invoice['timestamp']}\n"
            f"Total distance: {invoice['distance']:.2f} m  |  "
            f"Fulfillment time: {invoice['duration']:.2f} s"
        )
        self.invoice_totals.setText(
            f"Subtotal: ₹{invoice['subtotal']:,}  |  GST @ 12%: ₹{invoice['gst']:,.2f}  |  "
            f"Grand Total: ₹{invoice['grand_total']:,.2f}"
        )

    def export_latest_invoice(self):
        invoice = getattr(self, "latest_invoice", None)
        if invoice is None:
            QMessageBox.information(self, "No invoice", "Complete a dispatch before exporting a BOM.")
            return
        self.export_invoice(invoice)

    def export_invoice(self, invoice):
        path, _ = QFileDialog.getSaveFileName(
            self, "Export BOM CSV", f"{invoice['order_id']}.csv", "CSV files (*.csv)"
        )
        if not path:
            return
        try:
            with open(path, "w", newline="", encoding="utf-8-sig") as file:
                writer = csv.writer(file)
                writer.writerow(["SHRIRAM NAMKEEN — AUTOMATED WAREHOUSE DISPATCH BOM"])
                writer.writerow(["Order ID", invoice["order_id"]])
                writer.writerow(["Timestamp", invoice["timestamp"]])
                writer.writerow(["Total Distance (m)", f"{invoice['distance']:.2f}"])
                writer.writerow(["Fulfillment Time (s)", f"{invoice['duration']:.2f}"])
                writer.writerow([])
                writer.writerow([
                    "Rack ID", "Item Name (HSN 2106)", "Qty (Boxes)",
                    "Unit Price (₹)", "Line Total (₹)",
                ])
                for item in invoice["items"]:
                    writer.writerow([
                        item["rack"], f"{item['name']} (2106)", item["qty"],
                        item["price"], item["line_total"],
                    ])
                writer.writerow(["Subtotal (₹)", invoice["subtotal"]])
                writer.writerow(["GST @ 12% (₹)", invoice["gst"]])
                writer.writerow(["Grand Total (₹)", invoice["grand_total"]])
        except OSError as exc:
            QMessageBox.critical(self, "Export failed", f"Could not write the BOM CSV:\n{exc}")


def main(argv=None):
    app = QApplication([sys.argv[0], *(argv or [])])
    window = ShriramWarehouseWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
