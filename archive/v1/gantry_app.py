import sys
import csv
import time
import glob
import queue
import threading
from pathlib import Path
import cv2
import numpy as np
import serial
from pupil_apriltags import Detector

from PySide6.QtCore import Qt, QTimer, QThread, Signal
from PySide6.QtGui import QImage, QPixmap, QPainter, QColor, QPen, QFont
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QComboBox, QSpinBox, QDoubleSpinBox, QSlider,
    QTableWidget, QTableWidgetItem, QHeaderView, QGroupBox, QMessageBox
)

BOARD_W_MM = 700.0
BOARD_H_MM = 300.0
TAG_SIZE_MM = 50.0
OBJECT_TRACK_TOLERANCE_MM = 30.0
OBJECT_POSITION_ALPHA = 0.2
CAMERA_EXPOSURE = 300
ANCHOR_MOTION_THRESHOLD_PX = 8.0
CAMERA_SETTLE_FRAMES = 5
OBJECT_CONFIRMATION_FRAMES = 3
OBJECT_MAX_AREA_MM2 = 20000.0

BOARD_ANCHORS_MM = {
    0:  (45.0,  265.0),
    1:  (167.0, 265.0),
    2:  (289.0, 265.0),
    3:  (411.0, 265.0),
    4:  (533.0, 265.0),
    5:  (655.0, 265.0),
    6:  (45.0,  35.0),
    7:  (167.0, 35.0),
    8:  (289.0, 35.0),
    9:  (411.0, 35.0),
    10: (533.0, 35.0),
    11: (655.0, 35.0),
}


class SerialWorker(QThread):
    status_signal = Signal(str)
    move_done_signal = Signal(int)
    position_signal = Signal(int)
    zero_done_signal = Signal(int)

    def __init__(self):
        super().__init__()
        self.ser = None
        self.commands = queue.Queue()
        self.write_lock = threading.Lock()
        self.finished.connect(self._restart_if_queued)

    def connect_port(self, port):
        try:
            if self.ser and self.ser.is_open:
                self.ser.close()
            self.ser = serial.Serial(port, 115200, timeout=0.1)
            time.sleep(1.5)
            self.ser.reset_input_buffer()
            self.status_signal.emit(f"Connected: {port}")
            return True
        except Exception as e:
            self.status_signal.emit(f"Serial Error: {e}")
            return False

    def disconnect_port(self):
        if self.ser and self.ser.is_open:
            self.ser.close()
        self.status_signal.emit("Disconnected")

    def send_move(self, steps, delay_us=1200):
        if self.ser and self.ser.is_open:
            self._queue_command(f"MOVE {steps} {delay_us}\n")

    def send_zero(self):
        if self.ser and self.ser.is_open:
            self._queue_command("ZERO\n")

    def send_stop(self):
        if self.ser and self.ser.is_open:
            while True:
                try:
                    self.commands.get_nowait()
                except queue.Empty:
                    break
            self._write(b"STOP\n")

    def send_ping(self):
        if self.ser and self.ser.is_open:
            self._queue_command("PING\n")

    def _queue_command(self, command):
        self.commands.put(command)
        if not self.isRunning():
            self.start()

    def _restart_if_queued(self):
        if not self.commands.empty() and not self.isRunning():
            self.start()

    def _write(self, data):
        try:
            with self.write_lock:
                self.ser.write(data)
                self.ser.flush()
        except (serial.SerialException, OSError) as exc:
            self.status_signal.emit(f"Serial Error: {exc}")

    def run(self):
        while self.ser and self.ser.is_open:
            try:
                cmd = self.commands.get_nowait()
            except queue.Empty:
                return
            try:
                self.ser.reset_input_buffer()
                self._write(cmd.encode("utf-8"))
                while True:
                    if not self.ser or not self.ser.is_open:
                        return
                    line = self.ser.readline().decode("utf-8", errors="ignore").strip()
                    if line.startswith("DONE"):
                        pos = int(line.split()[1])
                        self.move_done_signal.emit(pos)
                        break
                    elif line.startswith("POS"):
                        self.position_signal.emit(int(line.split()[1]))
                    elif line.startswith("STOPPED"):
                        pos = int(line.split()[1])
                        self.move_done_signal.emit(pos)
                        break
                    elif line.startswith("ZEROED"):
                        self.zero_done_signal.emit(int(line.split()[1]))
                        break
                    elif line.startswith("PONG"):
                        self.status_signal.emit(f"Connected | Step Pos: {line.split()[1]}")
                        break
                    elif line.startswith("ERR"):
                        self.status_signal.emit(f"Controller Error: {line}")
                        break
            except Exception as e:
                self.status_signal.emit(f"Move Error: {e}")
                return


class BoardMapWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(210)
        self.detected_objects = {}
        self.visible_anchors = set()

    def update_state(self, objects_dict, visible_anchors):
        self.detected_objects = objects_dict
        self.visible_anchors = visible_anchors
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        margin = 24
        avail_w = self.width() - 2 * margin
        avail_h = self.height() - 2 * margin
        scale = min(avail_w / BOARD_W_MM, avail_h / BOARD_H_MM)

        board_px_w = BOARD_W_MM * scale
        board_px_h = BOARD_H_MM * scale
        ox = (self.width() - board_px_w) / 2
        oy = (self.height() - board_px_h) / 2

        painter.fillRect(int(ox), int(oy), int(board_px_w), int(board_px_h), QColor("#181c24"))
        painter.setPen(QPen(QColor("#38bdf8"), 2))
        painter.drawRect(int(ox), int(oy), int(board_px_w), int(board_px_h))

        painter.setPen(QPen(QColor("#262d3d"), 1))
        for gx in range(50, int(BOARD_W_MM), 50):
            px = ox + gx * scale
            painter.drawLine(int(px), int(oy), int(px), int(oy + board_px_h))
        for gy in range(50, int(BOARD_H_MM), 50):
            py = oy + board_px_h - gy * scale
            painter.drawLine(int(ox), int(py), int(ox + board_px_w), int(py))

        painter.setFont(QFont("Sans", 7))
        for aid, (ax, ay) in BOARD_ANCHORS_MM.items():
            px = ox + ax * scale
            py = oy + board_px_h - ay * scale
            sz = TAG_SIZE_MM * scale
            is_vis = aid in self.visible_anchors
            painter.setBrush(QColor("#0284c7") if is_vis else QColor("#334155"))
            painter.setPen(QPen(QColor("#7dd3fc") if is_vis else QColor("#64748b"), 1))
            painter.drawRect(int(px - sz / 2), int(py - sz / 2), int(sz), int(sz))
            painter.setPen(QColor("#f8fafc"))
            painter.drawText(int(px - 10), int(py + 4), f"{aid}")

        painter.setFont(QFont("Sans", 8, QFont.Bold))
        for oid, (x_mm, y_mm, theta) in self.detected_objects.items():
            px = ox + x_mm * scale
            py = oy + board_px_h - y_mm * scale
            painter.setBrush(QColor("#22c55e"))
            painter.setPen(QPen(QColor("#bbf7d0"), 2))
            painter.drawEllipse(int(px - 9), int(py - 9), 18, 18)
            painter.setPen(QColor("#4ade80"))
            painter.drawText(int(px + 12), int(py + 4), f"Obj #{oid} ({x_mm:.0f}, {y_mm:.0f})")


class GantryTrackerApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Disha Darshak - AprilTag Gantry Localization")
        self.resize(1380, 820)
        self.setStyleSheet("""
            QMainWindow, QWidget { background-color: #0f172a; color: #e2e8f0; font-family: "JetBrains Mono", sans-serif; }
            QGroupBox { border: 1px solid #334155; border-radius: 6px; margin-top: 10px; padding-top: 12px; font-weight: bold; color: #38bdf8; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }
            QPushButton { background-color: #1e293b; border: 1px solid #475569; border-radius: 5px; padding: 7px 12px; color: #f8fafc; font-weight: bold; }
            QPushButton:hover { background-color: #334155; border-color: #38bdf8; }
            QPushButton#primary { background-color: #0284c7; border-color: #38bdf8; }
            QPushButton#primary:hover { background-color: #0369a1; }
            QPushButton#danger { background-color: #991b1b; border-color: #f87171; }
            QComboBox, QSpinBox, QDoubleSpinBox { background-color: #1e293b; border: 1px solid #475569; border-radius: 4px; padding: 5px; color: #f8fafc; }
            QTableWidget { background-color: #1e293b; border: 1px solid #334155; gridline-color: #334155; }
            QHeaderView::section { background-color: #0f172a; color: #38bdf8; padding: 5px; border: 1px solid #334155; }
        """)

        self.cap = None
        self.detector = Detector(
            families="tag36h11",
            nthreads=4,
            quad_decimate=1.0,
            quad_sigma=0.0,
            refine_edges=1,
            decode_sharpening=0.35,
        )
        self.anchor_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self.tracked_registry = {}
        self.next_object_id = 1
        self.pending_tracks = []
        self.next_candidate_id = 1
        self.transform_cache = None
        self.previous_anchor_centers = {}
        self.stationary_frame_count = 0
        self.camera_stationary = False

        self.serial_worker = SerialWorker()
        self.serial_worker.status_signal.connect(self.on_serial_status)
        self.serial_worker.move_done_signal.connect(self.on_move_done)
        self.serial_worker.position_signal.connect(self.on_motor_position)
        self.serial_worker.zero_done_signal.connect(self.on_zero_done)
        self.auto_scanning = False
        self.scan_dir = 1
        self.scan_steps_remaining = 0
        self.motor_step_pos = 0
        self.position_offset_mm = 0.0
        self.motor_direction_sign = 1
        self.position_reference_valid = False
        self.calibration_observations = {}
        self.last_frame_width = 1280

        self.init_ui()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.process_frame)
        self.start_camera()

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        left_layout = QVBoxLayout()
        self.video_label = QLabel("Starting Lenovo webcam...")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(760, 540)
        self.video_label.setStyleSheet("background-color: #020617; border: 1px solid #334155; border-radius: 6px;")
        left_layout.addWidget(self.video_label, stretch=3)

        self.board_map = BoardMapWidget()
        left_layout.addWidget(self.board_map, stretch=1)
        main_layout.addLayout(left_layout, stretch=3)

        right_layout = QVBoxLayout()

        cam_group = QGroupBox("1. Camera Feed (Lenovo FHD Webcam)")
        cam_lay = QHBoxLayout(cam_group)
        self.cam_combo = QComboBox()
        self.populate_camera_devices()
        self.rotation_combo = QComboBox()
        for label, rotation in (
            ("0°", 0), ("90° CW", 90), ("180°", 180), ("270° CW", 270)
        ):
            self.rotation_combo.addItem(label, rotation)
        self.rotation_combo.setCurrentIndex(1)
        self.rotation_combo.currentIndexChanged.connect(
            self.on_camera_rotation_changed
        )
        self.aspect_ratio_combo = QComboBox()
        for label, resolution in (
            ("4:3 Uncropped (1280x960)", (1280, 960)),
            ("16:9 Widescreen (1280x720)", (1280, 720)),
            ("4:3 Fast (800x600)", (800, 600)),
            ("4:3 Low-Res (640x480)", (640, 480)),
        ):
            self.aspect_ratio_combo.addItem(label, resolution)
        self.aspect_ratio_combo.currentIndexChanged.connect(
            self.on_camera_format_changed
        )
        self.btn_cam = QPushButton("Restart Camera")
        self.btn_cam.clicked.connect(self.start_camera)
        cam_lay.addWidget(QLabel("Device:"))
        cam_lay.addWidget(self.cam_combo, stretch=1)
        cam_lay.addWidget(QLabel("Rotate:"))
        cam_lay.addWidget(self.rotation_combo)
        cam_lay.addWidget(QLabel("Aspect Ratio:"))
        cam_lay.addWidget(self.aspect_ratio_combo)
        cam_lay.addWidget(self.btn_cam)
        right_layout.addWidget(cam_group)

        esp_group = QGroupBox("2. ESP32 Stepper Control (A4988: DIR=12, STEP=14)")
        esp_lay = QVBoxLayout(esp_group)

        port_row = QHBoxLayout()
        self.port_combo = QComboBox()
        self.refresh_ports()
        self.btn_refresh = QPushButton("R")
        self.btn_refresh.setFixedWidth(36)
        self.btn_refresh.clicked.connect(self.refresh_ports)
        self.btn_connect = QPushButton("Connect ESP32")
        self.btn_connect.setObjectName("primary")
        self.btn_connect.clicked.connect(self.toggle_serial)
        port_row.addWidget(self.port_combo, stretch=1)
        port_row.addWidget(self.btn_refresh)
        port_row.addWidget(self.btn_connect)
        esp_lay.addLayout(port_row)

        self.lbl_esp_status = QLabel("Status: Disconnected | Step Pos: 0")
        self.lbl_esp_status.setStyleSheet("color: #94a3b8; font-size: 11px;")
        esp_lay.addWidget(self.lbl_esp_status)

        param_row = QHBoxLayout()
        self.spin_steps = QSpinBox()
        self.spin_steps.setRange(10, 5000)
        self.spin_steps.setValue(200)
        self.spin_steps.setSuffix(" steps")

        self.spin_delay = QSpinBox()
        self.spin_delay.setRange(400, 5000)
        self.spin_delay.setValue(1200)
        self.spin_delay.setSuffix(" us")

        param_row.addWidget(QLabel("Jog:"))
        param_row.addWidget(self.spin_steps)
        param_row.addWidget(QLabel("Delay:"))
        param_row.addWidget(self.spin_delay)
        esp_lay.addLayout(param_row)

        calibration_row = QHBoxLayout()
        self.spin_steps_per_mm = QDoubleSpinBox()
        self.spin_steps_per_mm.setRange(0.01, 100000.0)
        self.spin_steps_per_mm.setDecimals(2)
        self.spin_steps_per_mm.setValue(10.0)
        self.spin_steps_per_mm.setSuffix(" steps/mm")
        self.spin_steps_per_mm.setToolTip(
            "Auto-calibrates when anchor IDs 0/1 or 6/7 pass the camera center during gantry motion."
        )
        calibration_row.addWidget(QLabel("Scale:"))
        calibration_row.addWidget(self.spin_steps_per_mm, stretch=1)
        self.lbl_gantry_x = QLabel("Gantry X: 0.0 mm")
        calibration_row.addWidget(self.lbl_gantry_x)
        esp_lay.addLayout(calibration_row)

        jog_row = QHBoxLayout()
        self.btn_left = QPushButton("< Move Left (-)")
        self.btn_left.clicked.connect(lambda: self.jog_motor(-1))
        self.btn_right = QPushButton("Move Right (+) >")
        self.btn_right.clicked.connect(lambda: self.jog_motor(1))
        self.btn_zero = QPushButton("Set Zero")
        self.btn_zero.setToolTip("Set the current gantry position as X=0; use at the board's left edge.")
        self.btn_zero.clicked.connect(self.zero_motor_position)
        self.btn_stop = QPushButton("EMERGENCY STOP")
        self.btn_stop.setObjectName("danger")
        self.btn_stop.clicked.connect(self.emergency_stop)
        jog_row.addWidget(self.btn_left)
        jog_row.addWidget(self.btn_right)
        jog_row.addWidget(self.btn_zero)
        jog_row.addWidget(self.btn_stop)
        esp_lay.addLayout(jog_row)

        scan_row = QHBoxLayout()
        self.btn_scan = QPushButton("Start Auto-Scan Sweep")
        self.btn_scan.setObjectName("primary")
        self.btn_scan.clicked.connect(self.toggle_auto_scan)
        scan_row.addWidget(self.btn_scan)
        esp_lay.addLayout(scan_row)

        right_layout.addWidget(esp_group)

        obj_group = QGroupBox("3. Untagged Object Coordinates (Board Origin = Bottom-Left)")
        obj_lay = QVBoxLayout(obj_group)

        self.lbl_mode = QLabel("Localization Mode: Waiting for anchor tag (ID 0-11)...")
        self.lbl_mode.setStyleSheet("color: #fbbf24; font-size: 11px;")
        obj_lay.addWidget(self.lbl_mode)

        detection_group = QGroupBox("Untagged Object Detection")
        detection_lay = QVBoxLayout(detection_group)
        sensitivity_row = QHBoxLayout()
        sensitivity_row.addWidget(QLabel("Shadow Rejection Cutoff:"))
        self.shadow_cutoff_slider = QSlider(Qt.Horizontal)
        self.shadow_cutoff_slider.setRange(10, 120)
        self.shadow_cutoff_slider.setValue(30)
        self.lbl_shadow_cutoff = QLabel("30")
        self.shadow_cutoff_slider.valueChanged.connect(
            lambda value: self.lbl_shadow_cutoff.setText(str(value))
        )
        sensitivity_row.addWidget(self.shadow_cutoff_slider, stretch=1)
        sensitivity_row.addWidget(self.lbl_shadow_cutoff)
        detection_lay.addLayout(sensitivity_row)

        area_row = QHBoxLayout()
        self.spin_min_area = QDoubleSpinBox()
        self.spin_min_area.setRange(10.0, 100000.0)
        self.spin_min_area.setDecimals(0)
        self.spin_min_area.setValue(150.0)
        self.spin_min_area.setSuffix(" mm²")
        self.spin_max_area = QDoubleSpinBox()
        self.spin_max_area.setRange(100.0, 200000.0)
        self.spin_max_area.setDecimals(0)
        self.spin_max_area.setValue(OBJECT_MAX_AREA_MM2)
        self.spin_max_area.setSuffix(" mm²")
        area_row.addWidget(QLabel("Area min:"))
        area_row.addWidget(self.spin_min_area)
        area_row.addWidget(QLabel("max:"))
        area_row.addWidget(self.spin_max_area)
        detection_lay.addLayout(area_row)
        right_layout.addWidget(detection_group)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Object", "X (mm)", "Y (mm)", "Area (mm²)", "Angle (deg)"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        obj_lay.addWidget(self.table)

        btn_row = QHBoxLayout()
        self.btn_clear = QPushButton("Clear List")
        self.btn_clear.clicked.connect(self.clear_registry)
        self.btn_export = QPushButton("Export CSV")
        self.btn_export.setObjectName("primary")
        self.btn_export.clicked.connect(self.export_csv)
        btn_row.addWidget(self.btn_clear)
        btn_row.addWidget(self.btn_export)
        obj_lay.addLayout(btn_row)

        right_layout.addWidget(obj_group, stretch=1)
        main_layout.addLayout(right_layout, stretch=2)

    def refresh_ports(self):
        self.port_combo.clear()
        ports = sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*"))
        if ports:
            self.port_combo.addItems(ports)
        else:
            self.port_combo.addItem("/dev/ttyUSB0")

    def populate_camera_devices(self):
        self.cam_combo.clear()
        by_id_devices = sorted(glob.glob("/dev/v4l/by-id/*-video-index0"))
        if by_id_devices:
            for device in by_id_devices:
                name = Path(device).name
                label = "Lenovo FHD Webcam" if "lenovo" in name.casefold() else name
                self.cam_combo.addItem(label, device)
            lenovo_index = next(
                (
                    index for index, device in enumerate(by_id_devices)
                    if "lenovo" in Path(device).name.casefold()
                ),
                -1,
            )
            if lenovo_index >= 0:
                self.cam_combo.setCurrentIndex(lenovo_index)
            return

        fallback_devices = sorted(glob.glob("/dev/video*"))
        if not fallback_devices:
            fallback_devices = ["/dev/video2"]
        for device in fallback_devices:
            self.cam_combo.addItem(device, device)
        preferred_index = next(
            (i for i, device in enumerate(fallback_devices) if device.endswith("/video2")),
            0,
        )
        self.cam_combo.setCurrentIndex(preferred_index)

    def toggle_serial(self):
        if self.serial_worker.ser and self.serial_worker.ser.is_open:
            self.serial_worker.disconnect_port()
            self.btn_connect.setText("Connect ESP32")
        else:
            port = self.port_combo.currentText()
            if self.serial_worker.connect_port(port):
                self.btn_connect.setText("Disconnect")

    def on_serial_status(self, msg):
        self.lbl_esp_status.setText(f"Status: {msg}")

    def on_move_done(self, pos):
        self.on_motor_position(pos)
        self.lbl_esp_status.setText(f"Status: Connected | Step Pos: {pos}")
        if self.auto_scanning:
            QTimer.singleShot(250, self.step_auto_scan)

    def on_motor_position(self, pos):
        self.motor_step_pos = pos
        self.lbl_esp_status.setText(f"Status: Connected | Step Pos: {pos}")
        self.update_gantry_position_label()

    def update_gantry_position_label(self):
        if self.position_reference_valid:
            self.lbl_gantry_x.setText(f"Gantry X: {self.gantry_x_mm():.1f} mm")
        else:
            self.lbl_gantry_x.setText("Gantry X: unreferenced")

    def gantry_x_mm(self):
        return (
            self.motor_step_pos * self.motor_direction_sign
            / self.spin_steps_per_mm.value()
            + self.position_offset_mm
        )

    def zero_motor_position(self):
        if not (self.serial_worker.ser and self.serial_worker.ser.is_open):
            QMessageBox.warning(self, "ESP32 Not Connected", "Connect the ESP32 before setting the gantry zero.")
            return
        if self.serial_worker.isRunning():
            QMessageBox.warning(self, "Motor Busy", "Stop or wait for the motor before setting zero.")
            return
        self.auto_scanning = False
        self.serial_worker.send_zero()

    def on_zero_done(self, pos):
        self.motor_step_pos = 0
        self.position_offset_mm = 0.0
        self.motor_direction_sign = 1
        self.position_reference_valid = True
        self.calibration_observations.clear()
        self.update_gantry_position_label()
        self.lbl_esp_status.setText(f"Status: Connected | Step Pos: {pos}")

    def emergency_stop(self):
        self.auto_scanning = False
        self.scan_steps_remaining = 0
        self.btn_scan.setText("Start Auto-Scan Sweep")
        self.btn_scan.setObjectName("primary")
        self.btn_scan.setStyle(self.btn_scan.style())
        self.serial_worker.send_stop()
        self.lbl_esp_status.setText("Status: STOP requested")

    def jog_motor(self, direction):
        if not self.position_reference_valid:
            QMessageBox.warning(
                self, "Position Not Referenced",
                "Place the gantry at board X=0 and use Set Zero before moving.",
            )
            return
        if self.serial_worker.isRunning():
            QMessageBox.warning(self, "Motor Busy", "Wait for the current move or use Emergency Stop.")
            return
        steps = self.spin_steps.value() * direction
        delay = self.spin_delay.value()
        predicted_x = (
            self.gantry_x_mm()
            + steps * self.motor_direction_sign / self.spin_steps_per_mm.value()
        )
        if not 0.0 <= predicted_x <= BOARD_W_MM:
            QMessageBox.warning(
                self, "Travel Limit",
                f"Move blocked: predicted gantry X ({predicted_x:.1f} mm) is outside 0-700 mm.",
            )
            return
        self.serial_worker.send_move(steps, delay)

    def toggle_auto_scan(self):
        if self.auto_scanning:
            self.auto_scanning = False
            self.btn_scan.setText("Start Auto-Scan Sweep")
            self.btn_scan.setObjectName("primary")
            self.btn_scan.setStyle(self.btn_scan.style())
        else:
            if not (self.serial_worker.ser and self.serial_worker.ser.is_open):
                QMessageBox.warning(self, "ESP32 Not Connected", "Connect your ESP32 serial port first.")
                return
            if not self.position_reference_valid:
                QMessageBox.warning(
                    self, "Position Not Referenced",
                    "Place the gantry at board X=0 and use Set Zero before auto-scanning.",
                )
                return
            if self.serial_worker.isRunning():
                QMessageBox.warning(self, "Motor Busy", "Wait for the current move before starting auto-scan.")
                return
            self.auto_scanning = True
            self.scan_steps_remaining = 8
            self.btn_scan.setText("Stop Auto-Scan")
            self.btn_scan.setObjectName("danger")
            self.btn_scan.setStyle(self.btn_scan.style())
            self.step_auto_scan()

    def step_auto_scan(self):
        if not self.auto_scanning:
            return
        if self.scan_steps_remaining <= 0:
            self.scan_dir *= -1
            self.scan_steps_remaining = 8
        self.scan_steps_remaining -= 1
        steps = self.spin_steps.value() * self.scan_dir
        predicted_x = (
            self.gantry_x_mm()
            + steps * self.motor_direction_sign / self.spin_steps_per_mm.value()
        )
        if not 0.0 <= predicted_x <= BOARD_W_MM:
            self.emergency_stop()
            QMessageBox.warning(self, "Travel Limit", "Auto-scan stopped at the 0-700 mm soft travel limit.")
            return
        self.serial_worker.send_move(steps, self.spin_delay.value())

    def start_camera(self):
        self.transform_cache = None
        self.pending_tracks.clear()
        self.previous_anchor_centers.clear()
        self.stationary_frame_count = 0
        self.camera_stationary = False
        if self.cap:
            self.cap.release()
        selected_index = self.cam_combo.currentIndex()
        selected_device = self.cam_combo.currentData() or self.cam_combo.currentText()
        self.cap = self.open_camera_device(selected_device)
        if not self.cap.isOpened():
            self.cap.release()
            self.cap = None
            for index in range(self.cam_combo.count()):
                if index == selected_index:
                    continue
                device = self.cam_combo.itemData(index) or self.cam_combo.itemText(index)
                candidate = self.open_camera_device(device)
                if candidate.isOpened():
                    self.cap = candidate
                    self.cam_combo.setCurrentIndex(index)
                    self.video_label.setText(
                        f"Selected camera unavailable; using {self.cam_combo.currentText()}"
                    )
                    break
                candidate.release()
        if self.cap is None:
            self.video_label.setText(f"Could not open camera: {selected_device}")
            self.timer.stop()
            return
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        width, height = self.aspect_ratio_combo.currentData()
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_CONVERT_RGB, 1)
        self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
        self.cap.set(cv2.CAP_PROP_EXPOSURE, CAMERA_EXPOSURE)
        self.timer.start(30)

    def on_camera_rotation_changed(self):
        self.transform_cache = None
        self.pending_tracks.clear()

    def on_camera_format_changed(self):
        self.start_camera()

    @staticmethod
    def open_camera_device(device):
        resolved = Path(device).resolve()
        name = resolved.name
        if name.startswith("video") and name[5:].isdigit():
            return cv2.VideoCapture(int(name[5:]), cv2.CAP_V4L2)
        return cv2.VideoCapture(str(resolved), cv2.CAP_V4L2)

    def anchor_projection(self, anchor_det, points):
        ax_mm, ay_mm = BOARD_ANCHORS_MM[anchor_det.tag_id]
        c = anchor_det.corners

        side_px = np.mean([
            np.linalg.norm(c[1] - c[0]),
            np.linalg.norm(c[2] - c[1]),
            np.linalg.norm(c[3] - c[2]),
            np.linalg.norm(c[0] - c[3]),
        ])
        mm_per_px = TAG_SIZE_MM / max(side_px, 1e-5)

        vx = (c[1] - c[0]) / max(np.linalg.norm(c[1] - c[0]), 1e-5)
        vy = (c[0] - c[3]) / max(np.linalg.norm(c[0] - c[3]), 1e-5)

        image_delta = np.asarray(points, dtype=np.float64) - anchor_det.center
        return np.column_stack((
            ax_mm + image_delta @ vx * mm_per_px,
            ay_mm + image_delta @ vy * mm_per_px,
        ))

    def image_to_board(self, points, transform, x_offset_mm=0.0):
        points = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
        if transform["homography"] is not None:
            mapped = cv2.perspectiveTransform(points, transform["homography"]).reshape(-1, 2)
        else:
            anchors = transform["anchors"]
            points_flat = points.reshape(-1, 2)
            mapped = np.zeros((len(points_flat), 2), dtype=np.float64)
            for point_index, point in enumerate(points_flat):
                weights = np.array([
                    1.0 / max(float(np.linalg.norm(anchor.center - point)), 1.0)
                    for anchor in anchors
                ])
                projections = np.array([
                    self.anchor_projection(anchor, point.reshape(1, 2))[0]
                    for anchor in anchors
                ])
                mapped[point_index] = np.average(projections, axis=0, weights=weights)
        mapped[:, 0] += x_offset_mm
        return mapped

    def board_to_image(self, points, transform, x_offset_mm=0.0):
        board_points = np.asarray(points, dtype=np.float64).reshape(-1, 2).copy()
        board_points[:, 0] -= x_offset_mm
        if transform["homography"] is not None:
            inverse = np.linalg.inv(transform["homography"])
            return cv2.perspectiveTransform(
                board_points.astype(np.float32).reshape(-1, 1, 2), inverse
            ).reshape(-1, 2)

        anchors = transform["anchors"]
        image_points = np.zeros_like(board_points)
        for point_index, (x_mm, y_mm) in enumerate(board_points):
            projected = []
            weights = []
            for anchor in anchors:
                ax_mm, ay_mm = BOARD_ANCHORS_MM[anchor.tag_id]
                corners = anchor.corners
                side_px = np.mean([
                    np.linalg.norm(corners[(i + 1) % 4] - corners[i])
                    for i in range(4)
                ])
                mm_per_px = TAG_SIZE_MM / max(side_px, 1e-5)
                vx = (corners[1] - corners[0]) / max(
                    np.linalg.norm(corners[1] - corners[0]), 1e-5
                )
                vy = (corners[0] - corners[3]) / max(
                    np.linalg.norm(corners[0] - corners[3]), 1e-5
                )
                projected.append(
                    anchor.center
                    + vx * ((x_mm - ax_mm) / mm_per_px)
                    + vy * ((y_mm - ay_mm) / mm_per_px)
                )
                weights.append(1.0 / max(np.hypot(x_mm - ax_mm, y_mm - ay_mm), 1.0))
            image_points[point_index] = np.average(projected, axis=0, weights=weights)
        return image_points

    def detect_untagged_objects(
        self, gray, frame_bgr, transform, x_offset_mm, visible_anchors
    ):
        workspace_board = np.array([
            [25.0, 80.0], [675.0, 80.0], [675.0, 220.0], [25.0, 220.0]
        ])
        workspace_image = self.board_to_image(workspace_board, transform, x_offset_mm)
        workspace_mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.fillPoly(workspace_mask, [np.rint(workspace_image).astype(np.int32)], 255)

        anchor_mask = np.zeros(gray.shape, dtype=np.uint8)
        for anchor in visible_anchors:
            x, y, width, height = cv2.boundingRect(
                np.rint(anchor.corners).astype(np.int32)
            )
            padding = max(6, int(round(min(width, height) * 0.1)))
            cv2.rectangle(
                anchor_mask,
                (x - padding, y - padding),
                (x + width - 1 + padding, y + height - 1 + padding),
                255,
                -1,
            )
        workspace_mask[anchor_mask > 0] = 0
        if not np.any(workspace_mask):
            return []

        paper_kernel = np.ones((65, 65), np.uint8)
        paper_bg = cv2.dilate(gray, paper_kernel, iterations=2)
        diff = cv2.subtract(paper_bg, gray)
        intensity_mask = cv2.threshold(
            diff, self.shadow_cutoff_slider.value(), 255, cv2.THRESH_BINARY
        )[1]
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
        saturation_mask = cv2.threshold(hsv[:, :, 1], 35, 255, cv2.THRESH_BINARY)[1]
        lab_chroma = cv2.max(
            cv2.absdiff(lab[:, :, 1], np.full(gray.shape, 128, dtype=np.uint8)),
            cv2.absdiff(lab[:, :, 2], np.full(gray.shape, 128, dtype=np.uint8)),
        )
        lab_chroma_mask = cv2.threshold(lab_chroma, 15, 255, cv2.THRESH_BINARY)[1]
        chromatic_mask = cv2.bitwise_or(saturation_mask, lab_chroma_mask)
        binary = cv2.bitwise_or(intensity_mask, chromatic_mask)
        binary[workspace_mask == 0] = 0
        binary = cv2.morphologyEx(
            binary, cv2.MORPH_CLOSE,
            np.ones((13, 13), np.uint8)
        )
        binary = cv2.morphologyEx(
            binary, cv2.MORPH_OPEN,
            np.ones((7, 7), np.uint8)
        )
        binary[workspace_mask == 0] = 0

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        objects = []
        min_area = self.spin_min_area.value()
        max_area = self.spin_max_area.value()
        for contour in contours:
            moments = cv2.moments(contour)
            if moments["m00"] <= 0:
                continue
            rect = cv2.minAreaRect(contour)
            width_px, height_px = rect[1]
            aspect_ratio = max(width_px, height_px) / max(
                min(width_px, height_px), 1.0
            )
            if aspect_ratio > 4.5:
                continue
            contour_area_px = cv2.contourArea(contour)
            hull_area_px = cv2.contourArea(cv2.convexHull(contour))
            if hull_area_px <= 0 or contour_area_px / hull_area_px < 0.55:
                continue

            center = np.array([
                moments["m10"] / moments["m00"],
                moments["m01"] / moments["m00"],
            ])
            box_image = cv2.boxPoints(rect)
            box_board = self.image_to_board(box_image, transform, x_offset_mm)
            edges = np.roll(box_board, -1, axis=0) - box_board
            edge_lengths = np.linalg.norm(edges, axis=1)
            major_edge = int(np.argmax(edge_lengths))
            major_length = float(edge_lengths[major_edge])
            minor_length = float(np.min(edge_lengths))
            theta = float(np.degrees(np.arctan2(
                edges[major_edge, 1], edges[major_edge, 0]
            )))
            theta = (theta + 90.0) % 180.0 - 90.0

            simplified = cv2.approxPolyDP(
                contour, max(cv2.arcLength(contour, True) * 0.002, 1.0), True
            )
            contour_board = self.image_to_board(
                simplified.reshape(-1, 2), transform, x_offset_mm
            ).astype(np.float32).reshape(-1, 1, 2)
            area_mm2 = abs(float(cv2.contourArea(contour_board)))
            if not min_area <= area_mm2 <= max_area or minor_length < 6.0:
                continue

            center_board = self.image_to_board(
                center.reshape(1, 2), transform, x_offset_mm
            )[0]
            objects.append({
                "center_px": center,
                "center_mm": center_board,
                "box_px": box_image,
                "box_mm": box_board,
                "contour": contour,
                "area_mm2": area_mm2,
                "width_mm": major_length,
                "height_mm": minor_length,
                "theta_deg": theta,
            })
        return objects

    def update_object_tracks(self, detections):
        candidates = []
        for detection_index, detection in enumerate(detections):
            x_mm, y_mm = detection["center_mm"]
            for object_id, tracked in self.tracked_registry.items():
                distance = float(np.hypot(
                    x_mm - tracked["x_mm"], y_mm - tracked["y_mm"]
                ))
                if distance <= OBJECT_TRACK_TOLERANCE_MM:
                    candidates.append((distance, detection_index, object_id))

        matched_detections = set()
        matched_objects = set()
        for _, detection_index, object_id in sorted(candidates):
            if detection_index in matched_detections or object_id in matched_objects:
                continue
            self._store_object_track(
                object_id, detections[detection_index], smooth_position=True
            )
            matched_detections.add(detection_index)
            matched_objects.add(object_id)

        pending_candidates = []
        for detection_index, detection in enumerate(detections):
            if detection_index in matched_detections:
                continue
            x_mm, y_mm = detection["center_mm"]
            for pending_index, pending in enumerate(self.pending_tracks):
                distance = float(np.hypot(
                    x_mm - pending["center_mm"][0],
                    y_mm - pending["center_mm"][1],
                ))
                if distance <= OBJECT_TRACK_TOLERANCE_MM:
                    pending_candidates.append((distance, detection_index, pending_index))

        matched_pending = set()
        next_pending_tracks = []
        for _, detection_index, pending_index in sorted(pending_candidates):
            if detection_index in matched_detections or pending_index in matched_pending:
                continue
            detection = detections[detection_index]
            pending = self.pending_tracks[pending_index]
            center_mm = (
                (1.0 - OBJECT_POSITION_ALPHA) * pending["center_mm"]
                + OBJECT_POSITION_ALPHA * detection["center_mm"]
            )
            hit_count = pending["hit_count"] + 1
            matched_detections.add(detection_index)
            matched_pending.add(pending_index)

            if hit_count >= OBJECT_CONFIRMATION_FRAMES:
                object_id = self.next_object_id
                self.next_object_id += 1
                self._store_object_track(
                    object_id, detection, center_mm=center_mm
                )
            else:
                next_pending_tracks.append({
                    "candidate_id": pending["candidate_id"],
                    "center_mm": center_mm,
                    "hit_count": hit_count,
                })

        for detection_index, detection in enumerate(detections):
            if detection_index in matched_detections:
                continue
            next_pending_tracks.append({
                "candidate_id": self.next_candidate_id,
                "center_mm": np.asarray(detection["center_mm"], dtype=np.float64),
                "hit_count": 1,
            })
            self.next_candidate_id += 1
        self.pending_tracks = next_pending_tracks

    def _store_object_track(
        self, object_id, detection, center_mm=None, smooth_position=False
    ):
        center = np.asarray(
            detection["center_mm"] if center_mm is None else center_mm,
            dtype=np.float64,
        )
        previous = self.tracked_registry.get(object_id)
        if smooth_position and previous is not None:
            previous_center = np.array([previous["x_mm"], previous["y_mm"]])
            center = (
                (1.0 - OBJECT_POSITION_ALPHA) * previous_center
                + OBJECT_POSITION_ALPHA * center
            )
            area_mm2 = (
                (1.0 - OBJECT_POSITION_ALPHA) * previous["area_mm2"]
                + OBJECT_POSITION_ALPHA * detection["area_mm2"]
            )
            previous_theta = np.radians(2.0 * previous["theta_deg"])
            detection_theta = np.radians(2.0 * detection["theta_deg"])
            theta_vector = (
                (1.0 - OBJECT_POSITION_ALPHA)
                * np.array([np.cos(previous_theta), np.sin(previous_theta)])
                + OBJECT_POSITION_ALPHA
                * np.array([np.cos(detection_theta), np.sin(detection_theta)])
            )
            theta_deg = (
                np.degrees(np.arctan2(theta_vector[1], theta_vector[0])) / 2.0
                + 90.0
            ) % 180.0 - 90.0
        else:
            area_mm2 = detection["area_mm2"]
            theta_deg = detection["theta_deg"]
        self.tracked_registry[object_id] = {
            "x_mm": round(float(center[0]), 1),
            "y_mm": round(float(center[1]), 1),
            "theta_deg": round(float(theta_deg), 1),
            "area_mm2": round(float(area_mm2), 1),
            "width_mm": round(detection["width_mm"], 1),
            "height_mm": round(detection["height_mm"], 1),
            "timestamp": round(time.time(), 2),
        }

    def update_anchor_motion_state(self, anchors):
        current_centers = {
            anchor.tag_id: np.asarray(anchor.center, dtype=np.float64)
            for anchor in anchors
        }
        common_ids = current_centers.keys() & self.previous_anchor_centers.keys()
        has_motion_reference = bool(current_centers and common_ids)
        moved = has_motion_reference and any(
            np.linalg.norm(
                current_centers[tag_id] - self.previous_anchor_centers[tag_id]
            ) > ANCHOR_MOTION_THRESHOLD_PX
            for tag_id in common_ids
        )

        if not has_motion_reference or moved:
            self.stationary_frame_count = 0
        else:
            self.stationary_frame_count = min(
                self.stationary_frame_count + 1, CAMERA_SETTLE_FRAMES
            )
        self.previous_anchor_centers = current_centers
        self.camera_stationary = (
            self.stationary_frame_count >= CAMERA_SETTLE_FRAMES
        )
        return self.camera_stationary

    def process_frame(self):
        if not self.cap or not self.cap.isOpened():
            return
        ret, frame = self.cap.read()
        if not ret:
            return

        rotation = self.rotation_combo.currentData()
        if rotation == 90:
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        elif rotation == 180:
            frame = cv2.rotate(frame, cv2.ROTATE_180)
        elif rotation == 270:
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.last_frame_width = frame.shape[1]
        display = frame.copy()
        anchor_image = self.anchor_clahe.apply(gray)
        anchors = [
            det for det in self.detector.detect(anchor_image)
            if det.tag_id in BOARD_ANCHORS_MM
        ]
        camera_stationary = self.update_anchor_motion_state(anchors)
        img_pts = []
        board_pts = []

        for det in anchors:
            corners = det.corners.astype(int)
            cx, cy = int(det.center[0]), int(det.center[1])
            img_pts.append(det.center)
            board_pts.append(BOARD_ANCHORS_MM[det.tag_id])
            cv2.polylines(display, [corners], True, (255, 200, 0), 3)
            cv2.putText(
                display, f"ANCHOR {det.tag_id}", (cx - 45, cy - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 200, 0), 2
            )

        homography = None
        if len(anchors) >= 4:
            homography, _ = cv2.findHomography(
                np.array(img_pts, dtype=np.float32),
                np.array(board_pts, dtype=np.float32),
                cv2.RANSAC,
                3.0,
            )

        self.observe_calibration_anchors(anchors)
        self.update_gantry_position_label()

        if homography is not None:
            self.transform_cache = {
                "homography": homography,
                "anchors": anchors,
                "camera_x_mm": (
                    self.gantry_x_mm() if self.position_reference_valid else None
                ),
            }
        elif anchors and (
            self.transform_cache is None
            or self.transform_cache["homography"] is None
        ):
            self.transform_cache = {
                "homography": None,
                "anchors": anchors,
                "camera_x_mm": (
                    self.gantry_x_mm() if self.position_reference_valid else None
                ),
            }

        transform = self.transform_cache
        x_offset_mm = 0.0
        if transform is not None and homography is None:
            cached_x = transform["camera_x_mm"]
            if cached_x is not None and self.position_reference_valid:
                x_offset_mm = self.gantry_x_mm() - cached_x

        if transform is None:
            self.lbl_mode.setText("Mode: Waiting for perimeter anchor to establish board coordinates")
            self.lbl_mode.setStyleSheet("color: #fbbf24; font-size: 11px;")
            self.pending_tracks.clear()
        elif len(anchors) >= 4 and homography is not None:
            self.lbl_mode.setText(f"Mode: Full Homography ({len(anchors)} anchors visible)")
            self.lbl_mode.setStyleSheet("color: #4ade80; font-size: 11px;")
        elif transform["homography"] is not None:
            self.lbl_mode.setText(
                f"Mode: Cached Homography ({len(anchors)} anchors visible)"
            )
            self.lbl_mode.setStyleSheet("color: #38bdf8; font-size: 11px;")
        elif anchors:
            self.lbl_mode.setText(f"Mode: Weighted Anchor Projection ({len(anchors)} anchors visible)")
            self.lbl_mode.setStyleSheet("color: #38bdf8; font-size: 11px;")
        else:
            self.lbl_mode.setText(
                (
                    f"Mode: Cached anchor transform | Gantry X {self.gantry_x_mm():.1f} mm"
                    if self.position_reference_valid else
                    "Mode: Cached anchor transform (no current anchor)"
                )
            )
            self.lbl_mode.setStyleSheet("color: #fbbf24; font-size: 11px;")

        if not camera_stationary:
            self.lbl_mode.setText(
                f"{self.lbl_mode.text()} | Camera settling "
                f"{self.stationary_frame_count}/{CAMERA_SETTLE_FRAMES}"
            )
            self.pending_tracks.clear()

        objects = []
        if transform is not None:
            objects = self.detect_untagged_objects(
                gray, frame, transform, x_offset_mm, anchors
            )
            if camera_stationary:
                self.update_object_tracks(objects)

            for detection in objects:
                cv2.drawContours(display, [detection["contour"]], -1, (0, 255, 255), 1)
                cv2.polylines(
                    display, [np.rint(detection["box_px"]).astype(np.int32)],
                    True, (0, 255, 255), 1
                )
                cx, cy = np.rint(detection["center_px"]).astype(int)
                cv2.circle(display, (cx, cy), 3, (0, 255, 255), -1)
                cv2.putText(
                    display,
                    f"Candidate {detection['area_mm2']:.0f}mm2",
                    (cx + 6, cy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 255, 255), 1
                )

        self.board_map.update_state(
            {
                object_id: (
                    tracked["x_mm"], tracked["y_mm"], tracked["theta_deg"]
                )
                for object_id, tracked in self.tracked_registry.items()
            },
            {a.tag_id for a in anchors},
        )
        self.update_table()

        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qimg).scaled(
            self.video_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.video_label.setPixmap(pix)

    def observe_calibration_anchors(self, anchors):
        """Calibrate when known anchors cross the image center during gantry motion."""
        for anchor in anchors:
            anchor_x_mm = BOARD_ANCHORS_MM[anchor.tag_id][0]
            if abs(float(anchor.center[0]) - self.last_frame_width / 2) <= self.last_frame_width * 0.035:
                self.calibration_observations[anchor.tag_id] = (
                    self.motor_step_pos,
                    anchor_x_mm,
                )

        for first_id, second_id in ((0, 1), (6, 7)):
            if first_id not in self.calibration_observations or second_id not in self.calibration_observations:
                continue
            first_steps, first_x = self.calibration_observations[first_id]
            second_steps, second_x = self.calibration_observations[second_id]
            step_delta = abs(second_steps - first_steps)
            mm_delta = abs(second_x - first_x)
            if step_delta > 0 and mm_delta > 0:
                self.spin_steps_per_mm.setValue(step_delta / mm_delta)
                self.motor_direction_sign = (
                    1 if (second_x - first_x) * (second_steps - first_steps) > 0 else -1
                )
                self.position_offset_mm = (
                    first_x
                    - first_steps * self.motor_direction_sign / self.spin_steps_per_mm.value()
                )
                self.position_reference_valid = True
                self.lbl_mode.setText(
                    f"Auto-calibrated: {self.spin_steps_per_mm.value():.2f} steps/mm using IDs {first_id}/{second_id}"
                )
                self.calibration_observations.clear()
                break

    def update_table(self):
        self.table.setRowCount(len(self.tracked_registry))
        for row, (object_id, tracked) in enumerate(sorted(self.tracked_registry.items())):
            self.table.setItem(row, 0, QTableWidgetItem(f"Obj #{object_id}"))
            self.table.setItem(row, 1, QTableWidgetItem(f"{tracked['x_mm']:.1f}"))
            self.table.setItem(row, 2, QTableWidgetItem(f"{tracked['y_mm']:.1f}"))
            self.table.setItem(row, 3, QTableWidgetItem(f"{tracked['area_mm2']:.1f}"))
            self.table.setItem(row, 4, QTableWidgetItem(f"{tracked['theta_deg']:.1f}"))

    def clear_registry(self):
        self.tracked_registry.clear()
        self.pending_tracks.clear()
        self.next_object_id = 1
        self.next_candidate_id = 1
        self.update_table()

    def export_csv(self):
        path = Path(__file__).resolve().with_name("scanned_objects.csv")
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "object_id", "x_mm", "y_mm", "area_mm2", "width_mm",
                "height_mm", "theta_deg", "timestamp",
            ])
            for object_id, tracked in sorted(self.tracked_registry.items()):
                writer.writerow([
                    object_id, tracked["x_mm"], tracked["y_mm"],
                    tracked["area_mm2"], tracked["width_mm"],
                    tracked["height_mm"], tracked["theta_deg"],
                    tracked["timestamp"],
                ])
        QMessageBox.information(self, "CSV Saved", f"Saved {len(self.tracked_registry)} objects to:\n{path}")

    def closeEvent(self, event):
        self.auto_scanning = False
        self.timer.stop()
        self.serial_worker.send_stop()
        if self.cap:
            self.cap.release()
        self.serial_worker.disconnect_port()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = GantryTrackerApp()
    win.show()
    sys.exit(app.exec())
