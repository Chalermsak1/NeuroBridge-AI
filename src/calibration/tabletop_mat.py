"""
Stage 1A: Printable ArUco Tabletop Calibration Mat & 3D Extrinsics Solver
=========================================================================
Solves monocular camera depth/perspective ambiguity using an A3 landscape
(420 x 297 mm) printable fiducial placemat with four corner DICT_4X4_50 ArUco
markers, standardized SRRR 3D Drinking Task cup target zone, resting hand pad,
and bimanual towel workspace.

World Coordinate Frame (Right-Handed, millimeters):
  - Origin (0, 0, 0): Front-center edge of the mat (closest to patient torso).
  - +X: Rightward across the table (-210 mm to +210 mm).
  - +Y: Forward away from patient across the table (0 mm to +297 mm).
  - +Z: Vertically upward out of the table surface (tabletop plane is Z = 0).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MAT_WIDTH_MM: float = 420.0
MAT_HEIGHT_MM: float = 297.0
MARKER_SIZE_MM: float = 50.0

# Four corner marker centers (X_mm, Y_mm) on the A3 tabletop mat:
# ID 0: Near-Left, ID 1: Far-Left, ID 2: Far-Right, ID 3: Near-Right
MARKER_CENTERS_MM: dict[int, tuple[float, float]] = {
    0: (-170.0, 40.0),
    1: (-170.0, 257.0),
    2: (170.0, 257.0),
    3: (170.0, 40.0),
}

# Functional clinical target landmarks on the mat (X_mm, Y_mm, Z_mm)
CUP_TARGET_CENTER_MM: tuple[float, float, float] = (0.0, 235.0, 0.0)
RIGHT_HAND_START_MM: tuple[float, float, float] = (95.0, 55.0, 0.0)
LEFT_HAND_START_MM: tuple[float, float, float] = (-95.0, 55.0, 0.0)


def get_marker_corners_3d_mm(marker_id: int) -> np.ndarray:
    """
    Return (4, 3) float32 3D world coordinates (mm) of a marker's 4 corners
    in clockwise printed-image order: top-left, top-right, bottom-right, bottom-left.
    """
    cx, cy = MARKER_CENTERS_MM[marker_id]
    half = MARKER_SIZE_MM / 2.0
    return np.array(
        [
            [cx - half, cy + half, 0.0],  # Top-Left on mat
            [cx + half, cy + half, 0.0],  # Top-Right on mat
            [cx + half, cy - half, 0.0],  # Bottom-Right on mat
            [cx - half, cy - half, 0.0],  # Bottom-Left on mat
        ],
        dtype=np.float32,
    )


def _get_aruco_dict():
    return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def generate_printable_mat_png(output_path: Path | str, px_per_mm: float = 4.0) -> Path:
    """
    Render a clean, printable A3 tabletop calibration placemat PNG containing:
    - 4 corner DICT_4X4_50 ArUco markers (IDs 0..3) at exact physical scale
    - SRRR 3D Drinking Task cup target circle
    - Left/Right resting hand zones & Bimanual Towel Fold boundary
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    w_px = int(round(MAT_WIDTH_MM * px_per_mm))
    h_px = int(round(MAT_HEIGHT_MM * px_per_mm))
    canvas = np.full((h_px, w_px, 3), 255, dtype=np.uint8)

    def world_to_px(x_mm: float, y_mm: float) -> tuple[int, int]:
        u = int(round((x_mm + MAT_WIDTH_MM / 2.0) * px_per_mm))
        v = int(round((MAT_HEIGHT_MM - y_mm) * px_per_mm))
        return u, v

    # Outer border & bimanual towel fold workspace
    cv2.rectangle(canvas, (4, 4), (w_px - 5, h_px - 5), (40, 40, 40), 3)
    tl_towel = world_to_px(-125.0, 195.0)
    br_towel = world_to_px(125.0, 85.0)
    cv2.rectangle(canvas, tl_towel, br_towel, (180, 180, 180), 2, lineType=cv2.LINE_AA)
    cv2.putText(
        canvas,
        "BIMANUAL TOWEL FOLD WORKSPACE",
        (tl_towel[0] + 12, tl_towel[1] + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (130, 130, 130),
        1,
        cv2.LINE_AA,
    )

    # SRRR Drinking Task Cup Target Zone
    cup_u, cup_v = world_to_px(CUP_TARGET_CENTER_MM[0], CUP_TARGET_CENTER_MM[1])
    cup_r = int(round(42.0 * px_per_mm))
    cv2.circle(canvas, (cup_u, cup_v), cup_r, (30, 110, 210), 3, lineType=cv2.LINE_AA)
    cv2.circle(canvas, (cup_u, cup_v), 5, (30, 110, 210), -1)
    cv2.putText(
        canvas,
        "CUP TARGET (SRRR 3D DRINKING)",
        (cup_u - cup_r - 15, cup_v - cup_r - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (30, 110, 210),
        2,
        cv2.LINE_AA,
    )

    # Left & Right Hand Start Pads
    for label, (hx, hy, _) in [("LEFT HAND START", LEFT_HAND_START_MM), ("RIGHT HAND START", RIGHT_HAND_START_MM)]:
        hu, hv = world_to_px(hx, hy)
        hr = int(round(36.0 * px_per_mm))
        cv2.circle(canvas, (hu, hv), hr, (60, 150, 70), 2, lineType=cv2.LINE_AA)
        cv2.putText(
            canvas,
            label,
            (hu - hr + 6, hv + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (60, 150, 70),
            2,
            cv2.LINE_AA,
        )

    # Stamp 4 corner ArUco markers
    aruco_dict = _get_aruco_dict()
    m_px = int(round(MARKER_SIZE_MM * px_per_mm))
    for mid, (cx, cy) in MARKER_CENTERS_MM.items():
        tl_u, tl_v = world_to_px(cx - MARKER_SIZE_MM / 2.0, cy + MARKER_SIZE_MM / 2.0)
        marker_img = cv2.aruco.generateImageMarker(aruco_dict, mid, m_px)
        marker_bgr = cv2.cvtColor(marker_img, cv2.COLOR_GRAY2BGR)
        canvas[tl_v : tl_v + m_px, tl_u : tl_u + m_px] = marker_bgr
        cv2.putText(
            canvas,
            f"ID:{mid}",
            (tl_u, tl_v - 6 if tl_v > 20 else tl_v + m_px + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        canvas,
        "NEUROBRIDGE AI - CALIBRATED TABLETOP MICRO-LAB (A3: 420x297mm) - PATIENT EDGE",
        (int(w_px * 0.14), h_px - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (50, 50, 50),
        2,
        cv2.LINE_AA,
    )

    cv2.imwrite(str(out), canvas)
    return out


@dataclass(frozen=True)
class TabletopCalibrationResult:
    success: bool
    detected_marker_ids: tuple[int, ...]
    rvec: np.ndarray | None            # (3, 1) Rodrigues rotation (world -> camera)
    tvec_mm: np.ndarray | None         # (3, 1) translation in mm (world -> camera)
    R_world_to_cam: np.ndarray | None  # (3, 3) rotation matrix
    camera_position_world_mm: np.ndarray | None  # (3,) camera optical center in table world mm
    camera_elevation_deg: float | None           # pitch angle above horizontal tabletop plane
    camera_azimuth_deg: float | None             # horizontal viewing angle (0 = straight front, ±45 = diagonal)
    reprojection_rmse_px: float | None
    camera_matrix: np.ndarray

    def camera_to_world_mm(self, pts_cam_mm: np.ndarray) -> np.ndarray:
        """Transform 3D points (..., 3) from camera coordinates (mm) into tabletop world (mm)."""
        if not self.success or self.R_world_to_cam is None or self.tvec_mm is None:
            raise ValueError("Calibration did not succeed; cannot transform coordinates.")
        pts = np.asarray(pts_cam_mm, dtype=np.float64)
        shifted = pts - self.tvec_mm.reshape(3)
        return shifted @ self.R_world_to_cam  # equivalent to R^T @ (p_cam - t)

    def world_to_camera_mm(self, pts_world_mm: np.ndarray) -> np.ndarray:
        """Transform 3D points (..., 3) from tabletop world (mm) into camera coordinates (mm)."""
        if not self.success or self.R_world_to_cam is None or self.tvec_mm is None:
            raise ValueError("Calibration did not succeed; cannot transform coordinates.")
        pts = np.asarray(pts_world_mm, dtype=np.float64)
        return (pts @ self.R_world_to_cam.T) + self.tvec_mm.reshape(3)

    def evaluate_ergonomic_table_height(self, resting_elbow_world_z_mm: float) -> dict[str, object]:
        """
        Check whether home chair/sofa vs. table height creates an ergonomic mismatch.
        Ideal seated tabletop posture places resting forearm/elbow within [-45, +85] mm of Z=0.
        """
        if resting_elbow_world_z_mm < -60.0:
            status = "chair_too_low"
            advice = (
                "Patient elbow sits >6 cm below tabletop (likely low/soft sofa). "
                "Add a firm seat cushion so shoulder hiking is not forced biomechanically."
            )
        elif resting_elbow_world_z_mm > 110.0:
            status = "table_too_low"
            advice = "Tabletop sits >11 cm below resting elbow; raise table surface to prevent excessive trunk hunching."
        else:
            status = "ergonomic_ok"
            advice = "Chair-to-table height ratio is within normal ergonomic bounds."
        return {
            "status": status,
            "resting_elbow_z_mm": round(float(resting_elbow_world_z_mm), 1),
            "advice": advice,
        }


class TabletopMatCalibrator:
    """Detects printed ArUco tabletop markers and solves 3D metric camera extrinsics."""

    def __init__(self, min_markers: int = 2) -> None:
        self.min_markers = min_markers
        self.aruco_dict = _get_aruco_dict()
        self.detector_params = cv2.aruco.DetectorParameters()
        self.detector_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(self.aruco_dict, self.detector_params)

    @staticmethod
    def estimate_default_camera_matrix(width_px: int, height_px: int, hfov_deg: float = 65.0) -> np.ndarray:
        """Estimate pinhole intrinsics K for standard smartphone/webcam frames when uncalibrated."""
        fx = (width_px / 2.0) / np.tan(np.deg2rad(hfov_deg / 2.0))
        fy = fx
        cx = width_px / 2.0
        cy = height_px / 2.0
        return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    def calibrate_from_frame(
        self,
        frame_bgr: np.ndarray,
        camera_matrix: np.ndarray | None = None,
        dist_coeffs: np.ndarray | None = None,
    ) -> TabletopCalibrationResult:
        h, w = frame_bgr.shape[:2]
        K = camera_matrix if camera_matrix is not None else self.estimate_default_camera_matrix(w, h)
        dist = dist_coeffs if dist_coeffs is not None else np.zeros((4, 1), dtype=np.float64)

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
        corners_list, ids, _ = self.detector.detectMarkers(gray)

        if ids is None:
            return TabletopCalibrationResult(
                success=False,
                detected_marker_ids=(),
                rvec=None,
                tvec_mm=None,
                R_world_to_cam=None,
                camera_position_world_mm=None,
                camera_elevation_deg=None,
                camera_azimuth_deg=None,
                reprojection_rmse_px=None,
                camera_matrix=K,
            )

        obj_pts = []
        img_pts = []
        matched_ids = []

        for marker_corners, mid_arr in zip(corners_list, ids.flatten()):
            mid = int(mid_arr)
            if mid in MARKER_CENTERS_MM:
                matched_ids.append(mid)
                obj_pts.append(get_marker_corners_3d_mm(mid))
                img_pts.append(marker_corners.reshape(4, 2).astype(np.float32))

        if len(matched_ids) < self.min_markers:
            return TabletopCalibrationResult(
                success=False,
                detected_marker_ids=tuple(sorted(matched_ids)),
                rvec=None,
                tvec_mm=None,
                R_world_to_cam=None,
                camera_position_world_mm=None,
                camera_elevation_deg=None,
                camera_azimuth_deg=None,
                reprojection_rmse_px=None,
                camera_matrix=K,
            )

        obj_arr = np.vstack(obj_pts).astype(np.float64)
        img_arr = np.vstack(img_pts).astype(np.float64)

        ok, rvec, tvec = cv2.solvePnP(obj_arr, img_arr, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return TabletopCalibrationResult(
                success=False,
                detected_marker_ids=tuple(sorted(matched_ids)),
                rvec=None,
                tvec_mm=None,
                R_world_to_cam=None,
                camera_position_world_mm=None,
                camera_elevation_deg=None,
                camera_azimuth_deg=None,
                reprojection_rmse_px=None,
                camera_matrix=K,
            )

        R, _ = cv2.Rodrigues(rvec)
        cam_pos_world = -(R.T @ tvec).reshape(3)

        # Viewing geometry relative to mat center (0, MAT_HEIGHT/2, 0)
        rel = cam_pos_world - np.array([0.0, MAT_HEIGHT_MM / 2.0, 0.0])
        horiz_dist = float(np.hypot(rel[0], rel[1]))
        elev_deg = float(np.rad2deg(np.arctan2(rel[2], max(horiz_dist, 1e-6))))
        # Azimuth: 0 deg = directly in front of patient edge (X=0, Y<0), +45 deg = front-right diagonal
        azim_deg = float(np.rad2deg(np.arctan2(rel[0], -rel[1])))

        proj, _ = cv2.projectPoints(obj_arr, rvec, tvec, K, dist)
        rmse = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img_arr) ** 2, axis=1))))

        return TabletopCalibrationResult(
            success=True,
            detected_marker_ids=tuple(sorted(matched_ids)),
            rvec=rvec,
            tvec_mm=tvec,
            R_world_to_cam=R,
            camera_position_world_mm=cam_pos_world,
            camera_elevation_deg=elev_deg,
            camera_azimuth_deg=azim_deg,
            reprojection_rmse_px=rmse,
            camera_matrix=K,
        )
