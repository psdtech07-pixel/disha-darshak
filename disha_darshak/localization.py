"""AprilTag calibration, detection, tracking, and pose estimation."""

import time
from collections import deque
from itertools import permutations
from types import SimpleNamespace

import cv2
import numpy as np
from pupil_apriltags import Detector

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
RECTIFIED_PIXELS_PER_MM = 2
WARP_W = 1400
WARP_H = 600
OBJECT_MAX_AREA_MM2 = 20000.0
UNTAGGED_ROI_MM = (40.0, 660.0, 75.0, 225.0)
ANCHOR_COLOR_BGR = (255, 140, 0)
TAGGED_COLOR_BGR = (60, 220, 60)
UNTAGGED_COLOR_BGR = (0, 140, 255)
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

class LocalizationMixin:
    def initialize_localization(self):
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

    def detect_tags(self, gray_frame):
        return self.detector.detect(gray_frame)

    def estimate_tag_pose(self, detection, transform):
        corners_px = self.tag_corners_in_canonical_order(detection)
        corners_mm = self.transform_points(corners_px, transform)
        center_mm = self.transform_points(
            np.asarray(detection.center, dtype=np.float32).reshape(1, 2),
            transform,
        )[0]
        if not self.inside_board(center_mm):
            return None
        top_edge = corners_mm[1] - corners_mm[0]
        return {
            "corners_px": corners_px,
            "center_mm": center_mm,
            "angle_deg": float(np.degrees(np.arctan2(top_edge[1], top_edge[0]))),
            "area_mm2": abs(float(cv2.contourArea(corners_mm.astype(np.float32)))),
        }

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
            center_transform = LocalizationMixin.anchor_center_transform(anchors)

        for anchor in anchors:
            center_x, center_y = BOARD_ANCHORS_MM[anchor.tag_id]
            target_corners = np.asarray([
                (center_x + offset_x, center_y + offset_y)
                for offset_x, offset_y in corner_offsets
            ], dtype=np.float32)
            observed_corners = np.asarray(anchor.corners, dtype=np.float32)
            if center_transform is None:
                ordered_corners = LocalizationMixin.tag_corners_in_canonical_order(
                    anchor
                )
            else:
                estimated_board_corners = LocalizationMixin.transform_points(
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
        canonical_image_points = LocalizationMixin.transform_points(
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
        shadow_cutoff, min_area_mm2, max_area_mm2,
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
        cutoff = float(shadow_cutoff)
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
            if not min_area_mm2 <= area_mm2 <= max_area_mm2:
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
