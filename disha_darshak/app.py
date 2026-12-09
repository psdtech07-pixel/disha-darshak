"""PySide6 GUI for the Disha Darshak localization application."""

import csv
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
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

from .camera import (
    CAMERA_EXPOSURE,
    NO_CAMERA_MESSAGE,
    discover_camera_sources,
    get_camera_source,
    normalize_frame,
    open_video_file,
    read_frame,
    video_frame_interval_ms,
)
from .localization import (
    ANCHOR_COLOR_BGR,
    BOARD_ANCHORS_MM,
    BOARD_H_MM,
    BOARD_W_MM,
    OBJECT_MAX_AREA_MM2,
    OBJECT_MAX_MISSED_FRAMES,
    RECTIFIED_PIXELS_PER_MM,
    TAG_SIZE_MM,
    TAGGED_COLOR_BGR,
    TAGGED_OBJECT_IDS,
    UNTAGGED_COLOR_BGR,
    WARP_H,
    WARP_W,
    LocalizationMixin,
)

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


class DishaDarshakApp(LocalizationMixin, QMainWindow):
    def __init__(self, video_path=None):
        QMainWindow.__init__(self)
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
        self.initialize_localization()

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
            self.cap = open_video_file(self.video_path)
        except cv2.error as exc:
            self.cap = None
            self.video_label.setText(
                f"Could not open video file: {self.video_path}\n{exc}"
            )
            self._set_camera_status("● VIDEO OFFLINE", False)
            return
        if self.cap is None or not self.cap.isOpened():
            if self.cap is not None:
                self.cap.release()
            self.cap = None
            self.video_label.setText(f"Could not open video file: {self.video_path}")
            self._set_camera_status("● VIDEO OFFLINE", False)
            return
        self._set_camera_status("● VIDEO REPLAY", True)
        self.timer.start(video_frame_interval_ms(self.cap))

    def on_exposure_changed(self, value):
        self.exposure_value.setText(str(value))
        if (
            self.video_path is None
            and self.cap is not None
            and self.cap.isOpened()
        ):
            self.cap.set(cv2.CAP_PROP_EXPOSURE, value)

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
        ret, frame = read_frame(
            self.cap, loop_video=self.video_path is not None
        )
        if not ret or frame is None:
            if self.video_path is not None:
                self.timer.stop()
                self.video_label.setText(
                    f"Could not read video file: {self.video_path}"
                )
                self._set_camera_status("● VIDEO OFFLINE", False)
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

        frame, gray = normalize_frame(frame)
        detections = self.detect_tags(gray)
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
                pose = self.estimate_tag_pose(detection, local_transform)
                if pose is None:
                    continue
                corners_px = pose["corners_px"]
                center_mm = pose["center_mm"]
                tag_state = self.tagged_track_states.setdefault(
                    detection.tag_id, {"missed_frames": 0}
                )
                tag_state["missed_frames"] = 0
                stable = self.update_display_filter(
                    tag_state,
                    {
                        "x_mm": float(center_mm[0]),
                        "y_mm": float(center_mm[1]),
                        "angle_deg": pose["angle_deg"],
                        "area_mm2": pose["area_mm2"],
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
                self.shadow_cutoff_slider.value(),
                self.spin_min_area.value(),
                self.spin_max_area.value(),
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
        path = Path(__file__).resolve().parent.parent / "scanned_objects.csv"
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
