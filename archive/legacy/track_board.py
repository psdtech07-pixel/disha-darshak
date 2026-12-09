import csv
import time
from pathlib import Path

import cv2
import numpy as np
from pupil_apriltags import Detector

# Anchor tag centers (mm) from board_template_A1.pdf (Origin = bottom-left)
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

LOG_FILE = Path(__file__).resolve().with_name("detections_log.csv")

# Open Lenovo FHD Webcam (/dev/video2) in uncropped 4:3 (1280x960)
cap = cv2.VideoCapture("/dev/video2", cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 960)
cap.set(cv2.CAP_PROP_FPS, 30)

detector = Detector(
    families="tag36h11",
    nthreads=4,
    quad_decimate=1.0,
    quad_sigma=0.0,
    refine_edges=1,
    decode_sharpening=0.25,
)

H_img_to_board = None

with open(LOG_FILE, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["timestamp", "tag_id", "x_mm", "y_mm", "theta_deg", "anchors_visible"])

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Cannot read frame from /dev/video2")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        display = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        detections = detector.detect(gray)

        img_pts, board_pts, objects = [], [], []

        for det in detections:
            tag_id = det.tag_id
            cx, cy = det.center
            corners = det.corners.astype(int)

            if tag_id in BOARD_ANCHORS_MM:
                img_pts.append([cx, cy])
                board_pts.append(BOARD_ANCHORS_MM[tag_id])
                color = (255, 200, 0)
            else:
                objects.append(det)
                color = (0, 255, 0)

            cv2.polylines(display, [corners], True, color, 2)
            cv2.putText(
                display, f"ID:{tag_id}", (int(cx) - 20, int(cy) - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2
            )

        if len(img_pts) >= 4:
            H_img_to_board, _ = cv2.findHomography(
                np.array(img_pts, dtype=np.float32),
                np.array(board_pts, dtype=np.float32),
                cv2.RANSAC,
                3.0,
            )

        if H_img_to_board is not None:
            for obj in objects:
                pt_img = np.array([[[obj.center[0], obj.center[1]]]], dtype=np.float32)
                pt_mm = cv2.perspectiveTransform(pt_img, H_img_to_board)[0][0]

                c0 = np.array([[[obj.corners[0][0], obj.corners[0][1]]]], dtype=np.float32)
                c1 = np.array([[[obj.corners[1][0], obj.corners[1][1]]]], dtype=np.float32)
                c0_mm = cv2.perspectiveTransform(c0, H_img_to_board)[0][0]
                c1_mm = cv2.perspectiveTransform(c1, H_img_to_board)[0][0]
                theta_deg = np.degrees(np.arctan2(c1_mm[1] - c0_mm[1], c1_mm[0] - c0_mm[0]))

                writer.writerow([
                    round(time.time(), 3),
                    obj.tag_id,
                    round(float(pt_mm[0]), 2),
                    round(float(pt_mm[1]), 2),
                    round(float(theta_deg), 2),
                    len(img_pts),
                ])

                label = f"ID {obj.tag_id}: ({pt_mm[0]:.1f}, {pt_mm[1]:.1f}) mm | {theta_deg:.1f} deg"
                cv2.putText(
                    display, label, (int(obj.center[0]) - 60, int(obj.center[1]) + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2
                )

        cv2.putText(
            display, f"Anchors: {len(img_pts)}/12 | Objects: {len(objects)} | Press Q to quit",
            (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2
        )
        cv2.imshow("AprilTag Grayscale Uncropped (1280x960)", display)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
