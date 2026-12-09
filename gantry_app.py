import argparse
import csv
from collections import deque
from itertools import permutations
import platform
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from pupil_apriltags import Detector
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QFileDialog,
    QMessageBox,
    QVBoxLayout,
    QWidget,
)

BOARD_W_MM = 700.0
BOARD_H_MM = 300.0
TAG_SIZE_MM = 50.0
OBJECT_TRACK_TOLERANCE_MM = 30.0
OBJECT_CONFIRMATION_FRAMES = 5
OBJECT_MAX_MISSED_FRAMES = 15
HOMOGRAPHY_LOCK_FRAMES = 15
ANCHOR_SHIFT_RECOMPUTE_PX = 3.0
DISPLAY_POSITION_DEADBAND_MM = 1.5
DISPLAY_ANGLE_DEADBAND_DEG = 1.0
DISPLAY_INITIAL_FRAMES = 5
DISPLAY_EMA_ALPHA = 0.2
CAMERA_EXPOSURE = 300
RECTIFIED_PIXELS_PER_MM = 2
WARP_W = 1400
WARP_H = 600
OBJECT_MAX_AREA_MM2 = 20000.0
UNTAGGED_ROI_MM = (40.0, 660.0, 75.0, 225.0)
ANCHOR_COLOR_BGR = (255, 140, 0)
TAGGED_COLOR_BGR = (60, 220, 60)
UNTAGGED_COLOR_BGR = (0, 140, 255)
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 960
NO_CAMERA_MESSAGE = (
    "No camera detected — connect USB webcam and click Refresh, "
    "or click Load Video File"
)

BOARD_ANCHORS_MM = {
    0: (640.0, 35.0),
    1: (524.0, 35.0),
    2: (408.0, 35.0),
    3: (292.0, 35.0),
    4: (176.0, 35.0),
    5: (60.0, 35.0),
    6: (640.0, 265.0),
    7: (524.0, 265.0),
    8: (408.0, 265.0),
    9: (292.0, 265.0),
    10: (176.0, 265.0),
    11: (60.0, 265.0),
}

TAGGED_OBJECT_IDS = set(range(20, 40))
APRILTAG_IDEAL_CORNERS = np.array(
    [[-1.0, 1.0], [1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]],
    dtype=np.float32,
)


def frame_to_grayscale(frame):
    if len(frame.shape) == 3:
        if frame.shape[2] == 4:
            return cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
        if frame.shape[2] == 1:
            return frame[:, :, 0]
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return frame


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

    backends = _camera_backends()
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
            for backend in backends:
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


class BoardMapWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(220)
        self.setStyleSheet(
            "background: #202329; border: 1px solid #343941; border-radius: 4px;"
        )
        self.objects = []
        self.visible_anchors = set()

    def update_state(self, objects, visible_anchors):
        self.objects = objects
        self.visible_anchors = visible_anchors
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        margin = 24
        scale = min(
            (self.width() - 2 * margin) / BOARD_W_MM,
            (self.height() - 2 * margin) / BOARD_H_MM,
        )
        board_width = BOARD_W_MM * scale
        board_height = BOARD_H_MM * scale
        origin_x = (self.width() - board_width) / 2
        origin_y = (self.height() - board_height) / 2

        painter.fillRect(
            int(origin_x), int(origin_y), int(board_width), int(board_height),
            QColor("#E6E9EE"),
        )
        painter.setPen(QPen(QColor("#AAB3BF"), 1))
        painter.drawRect(
            int(origin_x), int(origin_y), int(board_width), int(board_height)
        )
        painter.setPen(QPen(QColor("#D1D6DE"), 1))
        for x_mm in range(50, int(BOARD_W_MM), 50):
            x = origin_x + x_mm * scale
            painter.drawLine(int(x), int(origin_y), int(x), int(origin_y + board_height))
        for y_mm in range(25, int(BOARD_H_MM), 25):
            y = origin_y + board_height - y_mm * scale
            painter.drawLine(int(origin_x), int(y), int(origin_x + board_width), int(y))

        painter.setFont(QFont("Sans", 8, QFont.Weight.DemiBold))
        for tag_id, (x_mm, y_mm) in BOARD_ANCHORS_MM.items():
            x = origin_x + x_mm * scale
            y = origin_y + board_height - y_mm * scale
            size = TAG_SIZE_MM * scale
            visible = tag_id in self.visible_anchors
            painter.setBrush(
                QColor("#3D78D8") if visible else QColor("#C5CCD5")
            )
            painter.setPen(QPen(QColor("#FFFFFF") if visible else QColor("#AAB3BF"), 1))
            painter.drawRect(
                int(x - size / 2), int(y - size / 2), int(size), int(size)
            )
            painter.setPen(QColor("#FFFFFF") if visible else QColor("#586271"))
            painter.drawText(int(x - 8), int(y + 3), str(tag_id))

        for item in self.objects:
            x = origin_x + item["x_mm"] * scale
            y = origin_y + board_height - item["y_mm"] * scale
            color = QColor("#3D78D8") if item["type"] == "Tagged" else QColor("#C78542")
            painter.setPen(QPen(color, 2))
            painter.setBrush(color)
            painter.drawEllipse(int(x - 4), int(y - 4), 8, 8)
            painter.drawLine(
                int(x), int(y),
                int(x + 10 * np.cos(np.radians(item["angle_deg"]))),
                int(y - 10 * np.sin(np.radians(item["angle_deg"]))),
            )
            painter.setPen(QColor("#38414C"))
            painter.drawText(int(x + 7), int(y - 6), item["label"])

        painter.setPen(QColor("#66717F"))
        painter.setFont(QFont("Sans", 7))
        painter.drawText(
            int(origin_x + 5),
            int(origin_y + board_height - 5),
            "0, 0",
        )


class GantryTrackerApp(QMainWindow):
    def __init__(self, video_path=None):
        super().__init__()
        self.setWindowTitle("Disha Darshak - Overhead Vision Localization")
        self.resize(1500, 900)
        self.setStyleSheet("""
            QMainWindow, QWidget {
                background: #17191D; color: #E5E9EF;
                font-family: "Noto Sans", "Segoe UI", sans-serif;
                font-size: 9pt;
            }
            QGroupBox {
                background: #202329; border: 1px solid #343941;
                border-radius: 6px; margin-top: 13px;
                padding: 14px 10px 10px;
                font-weight: 600; color: #E5E9EF;
            }
            QGroupBox::title {
                subcontrol-origin: margin; left: 10px; padding: 0 5px;
                color: #AEB8C5; background: #202329;
                font-size: 8pt; font-weight: 700;
            }
            QLabel { color: #E5E9EF; background: transparent; }
            QLabel#eyebrow {
                color: #86A7D8; font-size: 8pt; font-weight: 700;
            }
            QLabel#appTitle { font-size: 17pt; font-weight: 600; }
            QLabel#appSubtitle { color: #9CA6B4; font-size: 9pt; }
            QLabel#cameraState {
                color: #A8D1B4; background: #202923;
                border: 1px solid #34463A; border-radius: 4px;
                padding: 6px 10px; font-size: 8pt; font-weight: 700;
            }
            QLabel#cameraState[online="false"] {
                color: #D7A29A; background: #2A2222; border-color: #4B3432;
            }
            QLabel#metricLabel {
                color: #8F99A7; font-size: 8pt; font-weight: 700;
            }
            QLabel#metricValue { color: #E5E9EF; font-weight: 600; }
            QLabel#sectionLabel {
                color: #AEB8C5; font-size: 8pt; font-weight: 700;
            }
            QFrame#headerDivider { color: #343941; }
            QPushButton {
                background: #292D34; border: 1px solid #414751;
                border-radius: 4px; padding: 7px 11px; color: #E5E9EF;
            }
            QPushButton:hover { background: #343A44; border-color: #596372; }
            QPushButton:pressed { background: #252930; }
            QPushButton#primary {
                background: #3D78D8; border: 1px solid #3D78D8; color: white;
                font-weight: 600;
            }
            QPushButton#primary:hover { background: #4B88E8; }
            QComboBox, QDoubleSpinBox {
                background: #191B20; border: 1px solid #3B414A;
                border-radius: 4px; padding: 5px 7px; color: #E5E9EF;
                min-height: 20px;
            }
            QComboBox:hover, QDoubleSpinBox:hover { border-color: #596372; }
            QComboBox QAbstractItemView {
                background: #202329; color: #E5E9EF;
                selection-background-color: #344D72;
                border: 1px solid #414751;
            }
            QCheckBox {
                spacing: 8px; color: #D7DCE4; background: transparent;
            }
            QCheckBox::indicator {
                width: 14px; height: 14px; border-radius: 3px;
                border: 1px solid #59616D; background: #191B20;
            }
            QCheckBox::indicator:checked {
                background: #3D78D8; border-color: #3D78D8;
            }
            QSlider::groove:horizontal {
                height: 4px; background: #3B414A; border-radius: 2px;
            }
            QSlider::handle:horizontal {
                background: #B8C6D8; border: 2px solid #3D78D8;
                width: 11px; height: 11px; margin: -5px 0;
                border-radius: 6px;
            }
            QTableWidget {
                background: #191B20; alternate-background-color: #1E2127;
                selection-background-color: #2C4261;
                gridline-color: #2B3038; border: 1px solid #343941;
                border-radius: 4px;
            }
            QHeaderView::section {
                background: #252930; color: #AEB8C5;
                border: 0; border-bottom: 1px solid #343941;
                padding: 7px 5px; font-size: 8pt; font-weight: 700;
            }
            QTableWidget::item { padding: 5px; border-bottom: 1px solid #262A31; }
            QScrollBar:vertical { width: 9px; background: #191B20; }
            QScrollBar::handle:vertical {
                background: #414751; min-height: 24px; border-radius: 4px;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
        """)

        self.cap = None
        self.video_path = None
        self.transform_cache = None
        self.last_reprojection_error = None
        self.locked_homography = None
        self.locked_anchor_centers = {}
        self.locked_anchors = []
        self.locked_center_transform = None
        self.locked_reprojection_error = None
        self.locked_local_homographies = {}
        self.homography_candidates = deque(maxlen=HOMOGRAPHY_LOCK_FRAMES)
        self.candidate_anchor_centers = {}
        self.untagged_tracks = {}
        self.next_object_id = 1
        self.tagged_objects = {}
        self.tagged_track_states = {}
        self.detector = Detector(
            families="tag36h11",
            nthreads=4,
            quad_decimate=1.0,
            quad_sigma=0.0,
            refine_edges=1,
            decode_sharpening=0.35,
        )

        self.init_ui()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.process_frame)
        if video_path:
            self.start_video(video_path)
        else:
            self.start_camera()

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(16, 12, 16, 14)
        root_layout.setSpacing(10)

        header = QHBoxLayout()
        header.setContentsMargins(2, 0, 2, 0)
        brand = QVBoxLayout()
        brand.setSpacing(1)
        eyebrow = QLabel("DISHA DARSHAK  /  MACHINE VISION")
        eyebrow.setObjectName("eyebrow")
        title = QLabel("Overhead Localization")
        title.setObjectName("appTitle")
        subtitle = QLabel("700 x 300 mm workspace  ·  AprilTag 36h11")
        subtitle.setObjectName("appSubtitle")
        brand.addWidget(eyebrow)
        brand.addWidget(title)
        brand.addWidget(subtitle)
        header.addLayout(brand)
        header.addStretch(1)
        self.lbl_camera_state = QLabel("● CAMERA OFFLINE")
        self.lbl_camera_state.setObjectName("cameraState")
        self.lbl_camera_state.setProperty("online", False)
        header.addWidget(self.lbl_camera_state, alignment=Qt.AlignmentFlag.AlignVCenter)
        root_layout.addLayout(header)

        divider = QFrame()
        divider.setObjectName("headerDivider")
        divider.setFrameShape(QFrame.Shape.HLine)
        divider.setFixedHeight(1)
        divider.setStyleSheet("background: #343941; border: none;")
        root_layout.addWidget(divider)

        main_layout = QHBoxLayout()
        main_layout.setSpacing(12)
        root_layout.addLayout(main_layout, stretch=1)

        left_layout = QVBoxLayout()
        left_layout.setSpacing(10)
        view_row = QHBoxLayout()
        view_title = QLabel("LIVE CAMERA FEED")
        view_title.setObjectName("sectionLabel")
        view_row.addWidget(view_title)
        view_row.addStretch(1)
        self.rectified_view_check = QCheckBox("Rectified Top-Down View")
        view_row.addWidget(self.rectified_view_check)
        left_layout.addLayout(view_row)

        self.video_label = QLabel(NO_CAMERA_MESSAGE)
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setWordWrap(True)
        self.video_label.setMinimumSize(680, 400)
        self.video_label.setStyleSheet(
            "background: #111318; border: 1px solid #343941; border-radius: 5px;"
        )
        left_layout.addWidget(self.video_label, stretch=3)

        map_group = QGroupBox("BOARD MAP  ·  700 x 300 mm")
        map_layout = QVBoxLayout(map_group)
        self.board_map = BoardMapWidget()
        map_layout.addWidget(self.board_map)
        left_layout.addWidget(map_group, stretch=1)
        main_layout.addLayout(left_layout, stretch=65)

        right_layout = QVBoxLayout()
        right_layout.setSpacing(9)

        camera_group = QGroupBox("CAMERA CONTROLS")
        camera_layout = QVBoxLayout(camera_group)
        self.cam_combo = QComboBox()
        self.populate_camera_devices()
        self.cam_combo.currentIndexChanged.connect(self.start_camera)
        device_row = QHBoxLayout()
        device_label = QLabel("Device")
        device_label.setMinimumWidth(76)
        device_row.addWidget(device_label)
        device_row.addWidget(self.cam_combo, stretch=1)
        camera_layout.addLayout(device_row)

        rotation_row = QHBoxLayout()
        self.rotation_combo = QComboBox()
        for label, degrees in (
            ("0°", 0), ("90° CW", 90), ("180°", 180), ("90° CCW", 270)
        ):
            self.rotation_combo.addItem(label, degrees)
        rotation_label = QLabel("Rotate")
        rotation_label.setMinimumWidth(76)
        rotation_row.addWidget(rotation_label)
        rotation_row.addWidget(self.rotation_combo, stretch=1)
        camera_layout.addLayout(rotation_row)

        exposure_row = QHBoxLayout()
        self.exposure_slider = QSlider(Qt.Orientation.Horizontal)
        self.exposure_slider.setRange(1, 1000)
        self.exposure_slider.setValue(CAMERA_EXPOSURE)
        self.exposure_value = QLabel(str(CAMERA_EXPOSURE))
        exposure_label = QLabel("Exposure")
        exposure_label.setMinimumWidth(76)
        exposure_row.addWidget(exposure_label)
        exposure_row.addWidget(self.exposure_slider, stretch=1)
        exposure_row.addWidget(self.exposure_value)
        camera_layout.addLayout(exposure_row)
        self.exposure_slider.valueChanged.connect(self.on_exposure_changed)

        self.btn_cam = QPushButton("Restart Camera")
        self.btn_cam.clicked.connect(self.start_camera)
        self.btn_refresh_cameras = QPushButton("Refresh Cameras")
        self.btn_refresh_cameras.clicked.connect(self.refresh_camera_devices)
        self.btn_load_video = QPushButton("Load Video File")
        self.btn_load_video.clicked.connect(self.load_video_file)
        camera_layout.addWidget(self.btn_refresh_cameras)
        camera_layout.addWidget(self.btn_cam)
        camera_layout.addWidget(self.btn_load_video)
        right_layout.addWidget(camera_group)

        status_group = QGroupBox("SYSTEM STATUS")
        status_layout = QVBoxLayout(status_group)
        status_layout.setSpacing(7)
        status_fields = (
            ("ANCHORS", "0 / 12 LOCKED", "lbl_anchor_status"),
            ("HOMOGRAPHY", "Waiting for anchors", "lbl_homography_status"),
            ("REPROJECTION", "-- mm", "lbl_error_status"),
        )
        for field_label, initial_value, attribute in status_fields:
            row = QHBoxLayout()
            name = QLabel(field_label)
            name.setObjectName("metricLabel")
            value = QLabel(initial_value)
            value.setObjectName("metricValue")
            value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            setattr(self, attribute, value)
            row.addWidget(name)
            row.addStretch(1)
            row.addWidget(value)
            status_layout.addLayout(row)
        right_layout.addWidget(status_group)

        detection_group = QGroupBox("DETECTION SETTINGS")
        detection_layout = QVBoxLayout(detection_group)
        self.detect_tags_check = QCheckBox("Detect AprilTag Objects (IDs 20–39)")
        self.detect_tags_check.setChecked(True)
        self.detect_untagged_check = QCheckBox("Detect Untagged Objects")
        self.detect_untagged_check.setChecked(False)
        detection_layout.addWidget(self.detect_tags_check)
        detection_layout.addWidget(self.detect_untagged_check)

        self.untagged_settings = QWidget()
        settings_layout = QVBoxLayout(self.untagged_settings)
        settings_layout.setContentsMargins(0, 2, 0, 0)
        shadow_row = QHBoxLayout()
        shadow_row.addWidget(QLabel("Shadow Cutoff"))
        self.shadow_cutoff_slider = QSlider(Qt.Orientation.Horizontal)
        self.shadow_cutoff_slider.setRange(1, 120)
        self.shadow_cutoff_slider.setValue(30)
        self.shadow_value = QLabel("30")
        shadow_row.addWidget(self.shadow_cutoff_slider, stretch=1)
        shadow_row.addWidget(self.shadow_value)
        settings_layout.addLayout(shadow_row)
        self.shadow_cutoff_slider.valueChanged.connect(
            lambda value: self.shadow_value.setText(str(value))
        )

        area_row = QHBoxLayout()
        self.spin_min_area = QDoubleSpinBox()
        self.spin_min_area.setRange(1.0, 100000.0)
        self.spin_min_area.setDecimals(0)
        self.spin_min_area.setValue(150.0)
        self.spin_min_area.setSuffix(" mm²")
        self.spin_max_area = QDoubleSpinBox()
        self.spin_max_area.setRange(1.0, 200000.0)
        self.spin_max_area.setDecimals(0)
        self.spin_max_area.setValue(OBJECT_MAX_AREA_MM2)
        self.spin_max_area.setSuffix(" mm²")
        min_area_label = QLabel("Min")
        min_area_label.setObjectName("metricLabel")
        max_area_label = QLabel("Max")
        max_area_label.setObjectName("metricLabel")
        area_row.addWidget(min_area_label)
        area_row.addWidget(self.spin_min_area)
        area_row.addWidget(max_area_label)
        area_row.addWidget(self.spin_max_area)
        settings_layout.addLayout(area_row)
        detection_layout.addWidget(self.untagged_settings)
        self.untagged_settings.setEnabled(False)
        self.detect_untagged_check.toggled.connect(
            self.untagged_settings.setEnabled
        )
        right_layout.addWidget(detection_group)

        coordinates_group = QGroupBox("LIVE COORDINATES  ·  ORIGIN BOTTOM-LEFT")
        coordinates_layout = QVBoxLayout(coordinates_group)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["ID / Label", "Type", "X (mm)", "Y (mm)", "Angle (deg)", "Area (mm²)"]
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.verticalHeader().setDefaultSectionSize(30)
        coordinates_layout.addWidget(self.table)
        right_layout.addWidget(coordinates_group, stretch=1)

        action_row = QHBoxLayout()
        self.btn_clear = QPushButton("Clear History")
        self.btn_clear.clicked.connect(self.clear_history)
        self.btn_export = QPushButton("Export CSV")
        self.btn_export.setObjectName("primary")
        self.btn_export.clicked.connect(self.export_csv)
        action_row.addWidget(self.btn_clear)
        action_row.addWidget(self.btn_export)
        action_row.setSpacing(8)
        right_layout.addLayout(action_row)

        main_layout.addLayout(right_layout, stretch=35)

    def populate_camera_devices(self):
        previous = self.cam_combo.currentData()
        previous_source = (
            (previous["source"], previous["backend"])
            if isinstance(previous, dict)
            else None
        )
        blocked = self.cam_combo.blockSignals(True)
        self.cam_combo.clear()
        self.camera_sources = discover_camera_sources()
        for source in self.camera_sources:
            self.cam_combo.addItem(source["label"], source)
        if not self.camera_sources:
            self.cam_combo.addItem("No cameras detected", None)
        elif previous_source is not None:
            selected = next(
                (
                    index for index, source in enumerate(self.camera_sources)
                    if (source["source"], source["backend"]) == previous_source
                ),
                0,
            )
            self.cam_combo.setCurrentIndex(selected)
        self.cam_combo.blockSignals(blocked)

    def refresh_camera_devices(self):
        self.populate_camera_devices()
        if self.cap is None and self.camera_sources:
            self.start_camera()

    def load_video_file(self):
        path = QFileDialog.getOpenFileName(
            self,
            "Load Video File",
            "",
            "Video Files (*.mp4 *.avi *.mov *.mkv *.m4v);;All Files (*)",
        )[0]
        if path:
            self.start_video(path)

    def _reset_tracking_state(self):
        self.transform_cache = None
        self.last_reprojection_error = None
        self.clear_homography_lock()
        self.tagged_track_states.clear()
        self.untagged_tracks.clear()
        self.tagged_objects.clear()
        self.next_object_id = 1

    def _set_camera_status(self, text, online):
        self.lbl_camera_state.setText(text)
        self.lbl_camera_state.setProperty("online", online)
        self.lbl_camera_state.style().unpolish(self.lbl_camera_state)
        self.lbl_camera_state.style().polish(self.lbl_camera_state)

    def start_camera(self):
        self.timer.stop()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.video_path = None
        self._reset_tracking_state()
        self.cap = get_camera_source(self.cam_combo.currentData())
        if self.cap is None:
            self.video_label.setText(NO_CAMERA_MESSAGE)
            self._set_camera_status("● CAMERA OFFLINE", False)
            self.update_status(0, "Waiting for anchors", None)
            return

        self._set_camera_status("● CAMERA ONLINE", True)
        self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
        self.cap.set(cv2.CAP_PROP_EXPOSURE, self.exposure_slider.value())
        self.timer.start(30)

    def start_video(self, video_path):
        self.timer.stop()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self._reset_tracking_state()
        self.video_path = Path(video_path)
        try:
            self.cap = cv2.VideoCapture(str(self.video_path))
        except cv2.error as exc:
            self.cap = None
            self.video_label.setText(
                f"Could not open video file: {self.video_path}\n{exc}"
            )
            self._set_camera_status("● VIDEO OFFLINE", False)
            return
        if not self.cap.isOpened():
            self.cap.release()
            self.cap = None
            self.video_label.setText(f"Could not open video file: {self.video_path}")
            self._set_camera_status("● VIDEO OFFLINE", False)
            return
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            fps = 30.0
        self._set_camera_status("● VIDEO REPLAY", True)
        self.timer.start(max(1, round(1000 / fps)))

    def on_exposure_changed(self, value):
        self.exposure_value.setText(str(value))
        if (
            self.video_path is None
            and self.cap is not None
            and self.cap.isOpened()
        ):
            self.cap.set(cv2.CAP_PROP_EXPOSURE, value)

    @staticmethod
    def anchor_center_transform(anchors):
        if len(anchors) < 4:
            return None
        image_centers = np.asarray(
            [anchor.center for anchor in anchors], dtype=np.float32
        )
        board_centers = np.asarray(
            [BOARD_ANCHORS_MM[anchor.tag_id] for anchor in anchors],
            dtype=np.float32,
        )
        transform, _ = cv2.findHomography(image_centers, board_centers)
        return transform

    @staticmethod
    def anchor_correspondences(anchors, center_transform=None):
        image_points = []
        board_points = []
        half_tag = TAG_SIZE_MM / 2.0
        corner_offsets = (
            (-half_tag, half_tag),
            (half_tag, half_tag),
            (half_tag, -half_tag),
            (-half_tag, -half_tag),
        )
        if center_transform is None:
            center_transform = GantryTrackerApp.anchor_center_transform(anchors)

        for anchor in anchors:
            center_x, center_y = BOARD_ANCHORS_MM[anchor.tag_id]
            target_corners = np.asarray([
                (center_x + offset_x, center_y + offset_y)
                for offset_x, offset_y in corner_offsets
            ], dtype=np.float32)
            observed_corners = np.asarray(anchor.corners, dtype=np.float32)
            if center_transform is None:
                ordered_corners = GantryTrackerApp.tag_corners_in_canonical_order(
                    anchor
                )
            else:
                estimated_board_corners = GantryTrackerApp.transform_points(
                    observed_corners, center_transform
                )
                corner_costs = np.linalg.norm(
                    estimated_board_corners[:, np.newaxis, :]
                    - target_corners[np.newaxis, :, :],
                    axis=2,
                )
                observed_to_target = min(
                    permutations(range(4)),
                    key=lambda order: sum(
                        corner_costs[index, target_index]
                        for index, target_index in enumerate(order)
                    ),
                )
                ordered_corners = np.empty_like(observed_corners)
                for observed_index, target_index in enumerate(observed_to_target):
                    ordered_corners[target_index] = observed_corners[observed_index]
            image_points.extend(ordered_corners)
            board_points.extend(target_corners)
        return (
            np.asarray(image_points, dtype=np.float32),
            np.asarray(board_points, dtype=np.float32),
        )

    def local_homography(self, point_px, anchors, center_transform, cache):
        if len(anchors) < 4:
            return self.transform_cache
        nearest = sorted(
            anchors,
            key=lambda anchor: float(np.linalg.norm(anchor.center - point_px)),
        )[:min(6, len(anchors))]
        if len(nearest) < 4:
            return self.transform_cache
        anchor_ids = tuple(sorted(anchor.tag_id for anchor in nearest))
        if anchor_ids not in cache:
            image_points, board_points = self.anchor_correspondences(
                nearest, center_transform
            )
            local_transform, _ = cv2.findHomography(
                image_points, board_points, cv2.RANSAC, 3.0
            )
            cache[anchor_ids] = (
                local_transform if local_transform is not None
                else self.transform_cache
            )
        return cache[anchor_ids]

    def clear_homography_lock(self):
        self.locked_homography = None
        self.locked_anchor_centers.clear()
        self.locked_anchors = []
        self.locked_center_transform = None
        self.locked_reprojection_error = None
        self.locked_local_homographies.clear()
        self.homography_candidates.clear()
        self.candidate_anchor_centers.clear()

    def resolve_homography(self, anchors):
        anchor_ids = {anchor.tag_id for anchor in anchors}
        current_centers = {
            anchor.tag_id: np.asarray(anchor.center, dtype=np.float32)
            for anchor in anchors
        }
        complete_anchor_set = anchor_ids == set(BOARD_ANCHORS_MM)

        if self.locked_homography is not None:
            shifts = [
                np.linalg.norm(current_centers[tag_id] - locked_center)
                for tag_id, locked_center in self.locked_anchor_centers.items()
                if tag_id in current_centers
            ]
            if (
                complete_anchor_set
                and len(shifts) == len(BOARD_ANCHORS_MM)
                and max(shifts, default=0.0) <= ANCHOR_SHIFT_RECOMPUTE_PX
            ):
                self.transform_cache = self.locked_homography
                self.last_reprojection_error = self.locked_reprojection_error
                return (
                    self.locked_homography,
                    self.locked_anchors,
                    self.locked_center_transform,
                    "Full Homography (15-frame lock)",
                    self.locked_reprojection_error,
                )
            self.clear_homography_lock()

        if len(anchors) < 4:
            self.homography_candidates.clear()
            self.candidate_anchor_centers.clear()
            mode = "Cached" if self.transform_cache is not None else "Waiting for anchors"
            return self.transform_cache, anchors, None, mode, self.last_reprojection_error

        center_transform = self.anchor_center_transform(anchors)
        image_points, board_points = self.anchor_correspondences(
            anchors, center_transform
        )
        transform, _ = cv2.findHomography(
            image_points, board_points, cv2.RANSAC, 3.0
        )
        if transform is None:
            self.homography_candidates.clear()
            self.candidate_anchor_centers.clear()
            return (
                self.transform_cache, anchors, center_transform,
                "Cached" if self.transform_cache is not None else "Waiting for anchors",
                self.last_reprojection_error,
            )

        projected = self.transform_points(image_points, transform)
        errors = np.linalg.norm(projected - board_points, axis=1)
        reprojection_error = float(np.sqrt(np.mean(errors ** 2)))
        self.transform_cache = transform
        self.last_reprojection_error = reprojection_error

        if not complete_anchor_set or reprojection_error >= 2.0:
            self.homography_candidates.clear()
            self.candidate_anchor_centers.clear()
            return transform, anchors, center_transform, "Full Homography", reprojection_error

        if self.candidate_anchor_centers:
            candidate_shifts = [
                np.linalg.norm(current_centers[tag_id] - previous_center)
                for tag_id, previous_center in self.candidate_anchor_centers.items()
                if tag_id in current_centers
            ]
            if max(candidate_shifts, default=0.0) > ANCHOR_SHIFT_RECOMPUTE_PX:
                self.homography_candidates.clear()

        normalized_transform = transform / transform[2, 2]
        self.homography_candidates.append((
            normalized_transform,
            image_points.reshape(-1, 4, 2).copy(),
            np.asarray([anchor.center for anchor in anchors], dtype=np.float32),
        ))
        self.candidate_anchor_centers = current_centers
        if len(self.homography_candidates) < HOMOGRAPHY_LOCK_FRAMES:
            return (
                transform, anchors, center_transform,
                f"Full Homography ({len(self.homography_candidates)}/15)",
                reprojection_error,
            )

        averaged_transform = np.mean(
            [candidate[0] for candidate in self.homography_candidates], axis=0
        )
        averaged_transform /= averaged_transform[2, 2]
        averaged_points = np.mean(
            [candidate[1] for candidate in self.homography_candidates], axis=0
        )
        averaged_centers = np.mean(
            [candidate[2] for candidate in self.homography_candidates], axis=0
        )
        averaged_image_points = averaged_points.reshape(-1, 2)
        averaged_errors = np.linalg.norm(
            self.transform_points(averaged_image_points, averaged_transform)
            - board_points,
            axis=1,
        )
        averaged_error = float(np.sqrt(np.mean(averaged_errors ** 2)))
        if averaged_error >= 2.0:
            self.homography_candidates.clear()
            self.candidate_anchor_centers.clear()
            return transform, anchors, center_transform, "Full Homography", reprojection_error

        self.locked_homography = averaged_transform
        self.locked_anchors = [
            SimpleNamespace(
                tag_id=anchor.tag_id,
                center=averaged_centers[index],
                corners=averaged_points[index],
            )
            for index, anchor in enumerate(anchors)
        ]
        self.locked_anchor_centers = {
            anchor.tag_id: anchor.center.copy()
            for anchor in self.locked_anchors
        }
        self.locked_center_transform = self.anchor_center_transform(
            self.locked_anchors
        )
        self.locked_reprojection_error = averaged_error
        self.transform_cache = self.locked_homography
        self.last_reprojection_error = averaged_error
        return (
            self.locked_homography,
            self.locked_anchors,
            self.locked_center_transform,
            "Full Homography (15-frame lock)",
            averaged_error,
        )

    @staticmethod
    def tag_corners_in_canonical_order(detection):
        canonical_image_points = GantryTrackerApp.transform_points(
            APRILTAG_IDEAL_CORNERS, detection.homography
        )
        observed_corners = np.asarray(detection.corners, dtype=np.float32)
        distances = np.linalg.norm(
            canonical_image_points[:, np.newaxis, :] - observed_corners[np.newaxis, :, :],
            axis=2,
        )
        return observed_corners[np.argmin(distances, axis=1)]

    @staticmethod
    def transform_points(points, transform):
        return cv2.perspectiveTransform(
            np.asarray(points, dtype=np.float32).reshape(-1, 1, 2), transform
        ).reshape(-1, 2)

    @staticmethod
    def inside_board(point_mm):
        x_mm, y_mm = point_mm
        return (
            np.isfinite(x_mm)
            and np.isfinite(y_mm)
            and 0.0 <= x_mm <= BOARD_W_MM
            and 0.0 <= y_mm <= BOARD_H_MM
        )

    def detect_untagged_objects(
        self, gray, frame_bgr, transform, detections,
        anchors, center_transform, local_cache,
    ):
        image_from_board = np.linalg.inv(transform)
        x_min, x_max, y_min, y_max = UNTAGGED_ROI_MM
        roi_board = np.array([
            [x_min, y_min], [x_max, y_min],
            [x_max, y_max], [x_min, y_max],
        ], dtype=np.float32)
        roi_image = self.transform_points(roi_board, image_from_board)
        workspace_mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.fillPoly(
            workspace_mask,
            [np.rint(roi_image).astype(np.int32)],
            255,
        )

        exclusion_mask = np.zeros(gray.shape, dtype=np.uint8)
        for detection in detections:
            if detection.tag_id not in BOARD_ANCHORS_MM and detection.tag_id not in TAGGED_OBJECT_IDS:
                continue
            corners = np.rint(detection.corners).astype(np.int32)
            x, y, width, height = cv2.boundingRect(corners)
            padding = 15
            cv2.rectangle(
                exclusion_mask,
                (x - padding, y - padding),
                (x + width - 1 + padding, y + height - 1 + padding),
                255,
                -1,
            )
        workspace_mask[exclusion_mask > 0] = 0
        if not np.any(workspace_mask):
            return []

        lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
        center_sample_board = np.array([
            [190.0, 115.0], [510.0, 115.0],
            [510.0, 185.0], [190.0, 185.0],
        ], dtype=np.float32)
        center_sample_image = self.transform_points(
            center_sample_board, image_from_board
        )
        center_sample_mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.fillPoly(
            center_sample_mask,
            [np.rint(center_sample_image).astype(np.int32)],
            255,
        )
        center_sample_mask[exclusion_mask > 0] = 0
        sample_mask = center_sample_mask if np.any(center_sample_mask) else workspace_mask
        sample_pixels = lab[sample_mask > 0]
        if sample_pixels.size == 0:
            return []
        bright_cutoff = np.percentile(sample_pixels[:, 0], 60)
        board_background = np.median(
            sample_pixels[sample_pixels[:, 0] >= bright_cutoff], axis=0
        )
        lab_float = lab.astype(np.float32)
        board_background = board_background.astype(np.float32)
        delta_l = np.abs(lab_float[:, :, 0] - board_background[0])
        delta_a = lab_float[:, :, 1] - board_background[1]
        delta_b = lab_float[:, :, 2] - board_background[2]
        chroma_delta = cv2.magnitude(delta_a, delta_b)
        delta_e = cv2.magnitude(delta_l, chroma_delta)
        cutoff = float(self.shadow_cutoff_slider.value())
        brightness_differs = delta_l >= cutoff
        lab_color_differs = delta_e >= cutoff
        differs_from_shadow = (
            (chroma_delta >= max(8.0, cutoff * 0.25))
            | (delta_l >= cutoff * 2.0)
        )
        binary = np.where(
            brightness_differs & lab_color_differs & differs_from_shadow,
            255,
            0,
        ).astype(np.uint8)
        binary[workspace_mask == 0] = 0
        binary = cv2.morphologyEx(
            binary, cv2.MORPH_OPEN, np.ones((7, 7), dtype=np.uint8)
        )
        binary = cv2.morphologyEx(
            binary, cv2.MORPH_CLOSE, np.ones((7, 7), dtype=np.uint8)
        )
        binary[workspace_mask == 0] = 0

        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        objects = []
        for contour in contours:
            moments = cv2.moments(contour)
            if moments["m00"] <= 0:
                continue
            center_px = np.array(
                [moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]],
                dtype=np.float32,
            )
            local_transform = self.local_homography(
                center_px, anchors, center_transform, local_cache
            )
            if local_transform is None:
                continue
            center_mm = self.transform_points(
                center_px.reshape(1, 2), local_transform
            )[0]
            if not self.inside_board(center_mm):
                continue
            contour_board = self.transform_points(
                contour.reshape(-1, 2), local_transform
            ).astype(np.float32).reshape(-1, 1, 2)
            area_mm2 = abs(float(cv2.contourArea(contour_board)))
            if not self.spin_min_area.value() <= area_mm2 <= self.spin_max_area.value():
                continue

            rect = cv2.minAreaRect(contour)
            box_px = cv2.boxPoints(rect)
            box_mm = self.transform_points(box_px, local_transform)
            edges = np.roll(box_mm, -1, axis=0) - box_mm
            edge_lengths = np.linalg.norm(edges, axis=1)
            major_edge = int(np.argmax(edge_lengths))
            angle = float(np.degrees(np.arctan2(
                edges[major_edge, 1], edges[major_edge, 0]
            )))
            angle = (angle + 90.0) % 180.0 - 90.0
            objects.append({
                "center_mm": center_mm,
                "box_px": box_px,
                "area_mm2": area_mm2,
                "angle_deg": angle,
            })
        return objects

    @staticmethod
    def smooth_periodic_angle(previous, current, alpha, period):
        delta = (current - previous + period / 2.0) % period - period / 2.0
        value = previous + alpha * delta
        return (value + period / 2.0) % period - period / 2.0

    def update_display_filter(self, state, measurement, angle_period, restart=False):
        if restart or "raw_ema" not in state:
            state["raw_ema"] = dict(measurement)
            state["locked_display"] = dict(measurement)
            state["display_frames"] = 1
            return state["locked_display"]

        raw = state["raw_ema"]
        alpha = DISPLAY_EMA_ALPHA
        raw["x_mm"] = (1.0 - alpha) * raw["x_mm"] + alpha * measurement["x_mm"]
        raw["y_mm"] = (1.0 - alpha) * raw["y_mm"] + alpha * measurement["y_mm"]
        raw["angle_deg"] = self.smooth_periodic_angle(
            raw["angle_deg"], measurement["angle_deg"], alpha, angle_period
        )
        raw["area_mm2"] = (
            (1.0 - alpha) * raw["area_mm2"] + alpha * measurement["area_mm2"]
        )
        state["display_frames"] += 1

        locked = state["locked_display"]
        position_delta = np.hypot(
            raw["x_mm"] - locked["x_mm"],
            raw["y_mm"] - locked["y_mm"],
        )
        angle_delta = abs(
            (raw["angle_deg"] - locked["angle_deg"] + angle_period / 2.0)
            % angle_period - angle_period / 2.0
        )
        if (
            state["display_frames"] <= DISPLAY_INITIAL_FRAMES
            or position_delta > DISPLAY_POSITION_DEADBAND_MM
            or angle_delta > DISPLAY_ANGLE_DEADBAND_DEG
        ):
            state["locked_display"] = dict(raw)
        return state["locked_display"]

    def update_untagged_tracks(self, detections):
        candidates = []
        for detection_index, detection in enumerate(detections):
            x_mm, y_mm = detection["center_mm"]
            for object_id, tracked in self.untagged_tracks.items():
                distance = float(np.hypot(
                    x_mm - tracked["raw_ema"]["x_mm"],
                    y_mm - tracked["raw_ema"]["y_mm"],
                ))
                if distance <= OBJECT_TRACK_TOLERANCE_MM:
                    candidates.append((distance, detection_index, object_id))

        previous_misses = {
            object_id: tracked["missed_frames"]
            for object_id, tracked in self.untagged_tracks.items()
        }
        for tracked in self.untagged_tracks.values():
            tracked["missed_frames"] += 1

        matched_detections = set()
        matched_tracks = set()
        visible = []
        for _, detection_index, object_id in sorted(candidates):
            if detection_index in matched_detections or object_id in matched_tracks:
                continue
            detection = detections[detection_index]
            tracked = self.untagged_tracks[object_id]
            measurement = {
                "x_mm": float(detection["center_mm"][0]),
                "y_mm": float(detection["center_mm"][1]),
                "area_mm2": float(detection["area_mm2"]),
                "angle_deg": float(detection["angle_deg"]),
            }
            self.update_display_filter(
                tracked,
                measurement,
                180.0,
                restart=(
                    not tracked["confirmed"]
                    and previous_misses[object_id] > 0
                ),
            )
            tracked["last_seen"] = time.time()
            tracked["missed_frames"] = 0
            if not tracked["confirmed"]:
                tracked["hit_count"] = (
                    1 if previous_misses[object_id] else tracked["hit_count"] + 1
                )
                tracked["confirmed"] = (
                    tracked["hit_count"] >= OBJECT_CONFIRMATION_FRAMES
                )
            if tracked["confirmed"]:
                visible.append(
                    (object_id, detection, tracked["locked_display"])
                )
            matched_detections.add(detection_index)
            matched_tracks.add(object_id)

        for detection_index, detection in enumerate(detections):
            if detection_index in matched_detections:
                continue
            object_id = self.next_object_id
            self.next_object_id += 1
            tracked = {
                "last_seen": time.time(),
                "hit_count": 1,
                "missed_frames": 0,
                "confirmed": False,
            }
            self.update_display_filter(
                tracked,
                {
                    "x_mm": float(detection["center_mm"][0]),
                    "y_mm": float(detection["center_mm"][1]),
                    "area_mm2": float(detection["area_mm2"]),
                    "angle_deg": float(detection["angle_deg"]),
                },
                180.0,
                restart=True,
            )
            self.untagged_tracks[object_id] = tracked
        expired = [
            object_id for object_id, tracked in self.untagged_tracks.items()
            if tracked["missed_frames"] > OBJECT_MAX_MISSED_FRAMES
        ]
        for object_id in expired:
            del self.untagged_tracks[object_id]
        return visible

    def update_status(self, anchor_count, mode, reprojection_error):
        self.lbl_anchor_status.setText(f"{anchor_count:02d} / 12 LOCKED")
        self.lbl_homography_status.setText(mode)
        if reprojection_error is None:
            self.lbl_error_status.setText("-- mm")
        else:
            self.lbl_error_status.setText(f"{reprojection_error:.2f} mm")

    @staticmethod
    def draw_outline_label(frame, corners, label, color, thickness):
        points = np.rint(corners).astype(np.int32)
        cv2.polylines(
            frame, [points], True, color, thickness, cv2.LINE_AA
        )
        frame_height, frame_width = frame.shape[:2]
        text_size, baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
        )
        label_width, label_height = text_size
        x = int(np.clip(points[:, 0].min(), 0, max(0, frame_width - label_width - 8)))
        y = int(points[:, 1].min()) - 6
        if y - label_height - baseline - 6 < 0:
            y = int(points[:, 1].max()) + label_height + baseline + 8
        y = min(y, frame_height - baseline - 2)
        cv2.rectangle(
            frame,
            (x, y - label_height - baseline - 5),
            (min(frame_width - 1, x + label_width + 8), y + 2),
            color,
            cv2.FILLED,
        )
        cv2.putText(
            frame, label, (x + 4, y - baseline),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2,
            cv2.LINE_AA,
        )

    @staticmethod
    def draw_filled_label_at(frame, label, center_x, top_y, color):
        frame_height, frame_width = frame.shape[:2]
        text_size, baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
        )
        text_width, text_height = text_size
        x = int(np.clip(
            center_x - (text_width + 8) // 2,
            0,
            max(0, frame_width - text_width - 8),
        ))
        y = int(np.clip(
            top_y,
            0,
            max(0, frame_height - text_height - baseline - 6),
        ))
        cv2.rectangle(
            frame,
            (x, y),
            (x + text_width + 8, y + text_height + baseline + 6),
            color,
            cv2.FILLED,
        )
        cv2.putText(
            frame, label, (x + 4, y + text_height + 1),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2,
            cv2.LINE_AA,
        )

    def process_frame(self):
        if self.cap is None or not self.cap.isOpened():
            return
        try:
            ret, frame = self.cap.read()
        except cv2.error:
            ret, frame = False, None
        if not ret or frame is None:
            if self.video_path is not None:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                try:
                    ret, frame = self.cap.read()
                except cv2.error:
                    ret, frame = False, None
                if not ret or frame is None:
                    self.timer.stop()
                    self.video_label.setText(
                        f"Could not read video file: {self.video_path}"
                    )
                    self._set_camera_status("● VIDEO OFFLINE", False)
                    return
            else:
                self.timer.stop()
                self.cap.release()
                self.cap = None
                self.video_label.setText(NO_CAMERA_MESSAGE)
                self._set_camera_status("● CAMERA OFFLINE", False)
                self.update_status(0, "Waiting for anchors", None)
                return

        rotation = self.rotation_combo.currentData()
        if rotation == 90:
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        elif rotation == 180:
            frame = cv2.rotate(frame, cv2.ROTATE_180)
        elif rotation == 270:
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

        gray = frame_to_grayscale(frame)
        if len(frame.shape) == 2 or frame.shape[2] == 1:
            frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        elif frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        detections = self.detector.detect(gray)
        anchors = sorted([
            detection for detection in detections
            if detection.tag_id in BOARD_ANCHORS_MM
        ], key=lambda anchor: anchor.tag_id)
        transform, local_anchors, center_transform, mode, error = (
            self.resolve_homography(anchors)
        )
        self.update_status(len(anchors), mode, error)
        local_homography_cache = (
            self.locked_local_homographies
            if self.locked_homography is not None
            else {}
        )

        display = frame.copy()
        current_tagged = {}
        if transform is not None and self.detect_tags_check.isChecked():
            for detection in detections:
                if detection.tag_id not in TAGGED_OBJECT_IDS:
                    continue
                local_transform = self.local_homography(
                    detection.center,
                    local_anchors,
                    center_transform,
                    local_homography_cache,
                )
                if local_transform is None:
                    continue
                corners_px = self.tag_corners_in_canonical_order(detection)
                corners_mm = self.transform_points(corners_px, local_transform)
                center_mm = self.transform_points(
                    np.asarray(detection.center, dtype=np.float32).reshape(1, 2),
                    local_transform,
                )[0]
                if not self.inside_board(center_mm):
                    continue
                top_edge = corners_mm[1] - corners_mm[0]
                angle = float(np.degrees(np.arctan2(top_edge[1], top_edge[0])))
                area = abs(float(cv2.contourArea(corners_mm.astype(np.float32))))
                tag_state = self.tagged_track_states.setdefault(
                    detection.tag_id, {"missed_frames": 0}
                )
                tag_state["missed_frames"] = 0
                stable = self.update_display_filter(
                    tag_state,
                    {
                        "x_mm": float(center_mm[0]),
                        "y_mm": float(center_mm[1]),
                        "angle_deg": angle,
                        "area_mm2": area,
                    },
                    360.0,
                )
                current_tagged[detection.tag_id] = {
                    "label": f"Tag #{detection.tag_id}",
                    "type": "Tagged",
                    "x_mm": stable["x_mm"],
                    "y_mm": stable["y_mm"],
                    "angle_deg": stable["angle_deg"],
                    "area_mm2": stable["area_mm2"],
                }
                self.draw_outline_label(
                    display,
                    corners_px,
                    (
                        f"Tag #{detection.tag_id} "
                        f"({stable['x_mm']:.0f}, {stable['y_mm']:.0f})"
                    ),
                    TAGGED_COLOR_BGR,
                    4,
                )
        self.tagged_objects = current_tagged
        detected_tag_ids = set(current_tagged)
        for tag_id in list(self.tagged_track_states):
            if tag_id not in detected_tag_ids:
                state = self.tagged_track_states[tag_id]
                state["missed_frames"] += 1
                if state["missed_frames"] > OBJECT_MAX_MISSED_FRAMES:
                    del self.tagged_track_states[tag_id]

        untagged_detections = []
        if (
            transform is not None
            and self.detect_untagged_check.isChecked()
        ):
            untagged_detections = self.detect_untagged_objects(
                gray,
                frame,
                transform,
                detections,
                local_anchors,
                center_transform,
                local_homography_cache,
            )
        visible_untagged = self.update_untagged_tracks(untagged_detections)
        for object_id, detection, stable in visible_untagged:
            self.draw_outline_label(
                display,
                detection["box_px"],
                f"Obj #{object_id} ({stable['x_mm']:.0f}, {stable['y_mm']:.0f})",
                UNTAGGED_COLOR_BGR,
                4,
            )

        rectified_view = (
            self.rectified_view_check.isChecked() and transform is not None
        )
        for detection in detections:
            if detection.tag_id not in BOARD_ANCHORS_MM:
                continue
            anchor_corners = self.tag_corners_in_canonical_order(detection)
            if rectified_view:
                cv2.polylines(
                    display,
                    [np.rint(anchor_corners).astype(np.int32)],
                    True,
                    ANCHOR_COLOR_BGR,
                    3,
                    cv2.LINE_AA,
                )
            else:
                self.draw_outline_label(
                    display,
                    anchor_corners,
                    f"Anchor {detection.tag_id}",
                    ANCHOR_COLOR_BGR,
                    3,
                )

        if self.rectified_view_check.isChecked() and transform is not None:
            board_to_warp = np.array([
                [RECTIFIED_PIXELS_PER_MM, 0, 0],
                [0, -RECTIFIED_PIXELS_PER_MM, WARP_H],
                [0, 0, 1],
            ], dtype=np.float64)
            H_img_to_warp = board_to_warp @ transform
            display = cv2.warpPerspective(
                display, H_img_to_warp, (WARP_W, WARP_H)
            )
            for anchor in anchors:
                center_x_mm, center_y_mm = BOARD_ANCHORS_MM[anchor.tag_id]
                if center_y_mm > BOARD_H_MM / 2.0:
                    label_y_mm = center_y_mm - TAG_SIZE_MM / 2.0 - 5.0
                else:
                    label_y_mm = center_y_mm + TAG_SIZE_MM / 2.0 + 5.0
                label_top = int(
                    (BOARD_H_MM - label_y_mm) * RECTIFIED_PIXELS_PER_MM
                )
                self.draw_filled_label_at(
                    display,
                    f"Anchor {anchor.tag_id}",
                    center_x_mm * RECTIFIED_PIXELS_PER_MM,
                    label_top,
                    ANCHOR_COLOR_BGR,
                )
        elif self.rectified_view_check.isChecked():
            cv2.putText(
                display, "Waiting for 4 reference anchors to rectify",
                (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (220, 220, 220), 1, cv2.LINE_AA,
            )

        rows = list(self.tagged_objects.values())
        if self.detect_untagged_check.isChecked():
            for object_id, tracked in sorted(self.untagged_tracks.items()):
                if not tracked["confirmed"]:
                    continue
                rows.append({
                    "label": f"Obj #{object_id}",
                    "type": "Untagged",
                    "x_mm": tracked["locked_display"]["x_mm"],
                    "y_mm": tracked["locked_display"]["y_mm"],
                    "angle_deg": tracked["locked_display"]["angle_deg"],
                    "area_mm2": tracked["locked_display"]["area_mm2"],
                })
        self.update_table(rows)
        self.board_map.update_state(
            rows, {anchor.tag_id for anchor in anchors}
        )
        self.show_frame(display)

    def show_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width, channels = rgb.shape
        image = QImage(
            rgb.data, width, height, channels * width, QImage.Format.Format_RGB888
        ).copy()
        pixmap = QPixmap.fromImage(image).scaled(
            self.video_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.video_label.setPixmap(pixmap)

    def update_table(self, rows):
        self.table.setRowCount(len(rows))
        for row, item in enumerate(rows):
            values = (
                item["label"],
                item["type"],
                f'{item["x_mm"]:.1f}',
                f'{item["y_mm"]:.1f}',
                f'{item["angle_deg"]:.1f}',
                f'{item["area_mm2"]:.1f}',
            )
            for column, value in enumerate(values):
                self.table.setItem(row, column, QTableWidgetItem(value))

    def clear_history(self):
        self.untagged_tracks.clear()
        self.tagged_track_states.clear()
        self.next_object_id = 1
        self.update_table(list(self.tagged_objects.values()))
        self.board_map.update_state(
            list(self.tagged_objects.values()), self.board_map.visible_anchors
        )

    def export_csv(self):
        path = Path(__file__).resolve().with_name("scanned_objects.csv")
        rows = list(self.tagged_objects.values())
        if self.detect_untagged_check.isChecked():
            for object_id, tracked in sorted(self.untagged_tracks.items()):
                if not tracked["confirmed"]:
                    continue
                rows.append({
                    "label": f"Obj #{object_id}",
                    "type": "Untagged",
                    "x_mm": tracked["locked_display"]["x_mm"],
                    "y_mm": tracked["locked_display"]["y_mm"],
                    "angle_deg": tracked["locked_display"]["angle_deg"],
                    "area_mm2": tracked["locked_display"]["area_mm2"],
                })
        with path.open("w", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(
                ["id_label", "type", "x_mm", "y_mm", "angle_deg", "area_mm2"]
            )
            for item in rows:
                writer.writerow([
                    item["label"], item["type"], item["x_mm"], item["y_mm"],
                    item["angle_deg"], item["area_mm2"],
                ])
        QMessageBox.information(
            self, "CSV Exported", f"Saved {len(rows)} detections to:\n{path}"
        )

    def closeEvent(self, event):
        self.timer.stop()
        if self.cap is not None:
            self.cap.release()
        event.accept()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Overhead camera localization")
    parser.add_argument("--video", help="replay a video file instead of a camera")
    args, qt_args = parser.parse_known_args()
    app = QApplication([sys.argv[0], *qt_args])
    window = GantryTrackerApp(video_path=args.video)
    window.show()
    sys.exit(app.exec())
