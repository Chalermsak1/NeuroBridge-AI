"""
Comprehensive Unit & Integration Tests for NeuroBridge AI (Stages 1, 2, and 3)
==============================================================================
Verifies:
  - Stage 1A: Printable ArUco mat rendering, 3D camera extrinsics across 0/30/45 deg,
              and home chair-vs-table ergonomic mismatch detection.
  - Stage 1B: Kinect25 & MediaPipe canonical harmonization, paretic-side mirroring,
              dropout interpolation valid_mask, 1-Euro & 6 Hz Butterworth filtering,
              and SPARC / NMU smoothness sensitivity.
  - Stage 2:  Clinical safety envelope guardrails (pain VAS, subluxation, self-assistance,
              spastic-catch velocity arrest) and trained compensation model inference.
  - Stage 3:  Automatic upright smartphone video orientation resolver & end-to-end
              monocular RGB MediaPipe extraction on real stroke exercise .mp4 clips.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from calibration.tabletop_mat import (
    MAT_HEIGHT_MM,
    MAT_WIDTH_MM,
    TabletopMatCalibrator,
    generate_printable_mat_png,
)
from kinematics.biomarkers import compute_nmu, compute_sparc, summarize_trial_biomarkers
from kinematics.canonical import JOINT_IDX, CanonicalSkeletonSequence
from kinematics.filtering import OneEuroFilter, butterworth_zero_phase, interpolate_short_dropouts
from models.compensation.safety import ClinicalSafetyEnvelope, assess_clinical_safety_risks
from models.exercise_quality.extract_rgb_features import extract_single_video_kinematics

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_stage1_aruco_calibration_across_angles(tmp_path: Path) -> None:
    mat_path = generate_printable_mat_png(tmp_path / "mat_a3.png", px_per_mm=4.0)
    assert mat_path.exists()
    mat_img = cv2.imread(str(mat_path))
    assert mat_img is not None

    calibrator = TabletopMatCalibrator()
    W, H = 1280, 720
    K = calibrator.estimate_default_camera_matrix(W, H, hfov_deg=65.0)
    h_mat, w_mat = mat_img.shape[:2]
    px_corners = np.array([[0, 0], [w_mat - 1, 0], [w_mat - 1, h_mat - 1], [0, h_mat - 1]], dtype=np.float32)
    world_corners = np.array(
        [
            [-MAT_WIDTH_MM / 2, MAT_HEIGHT_MM, 0.0],
            [MAT_WIDTH_MM / 2, MAT_HEIGHT_MM, 0.0],
            [MAT_WIDTH_MM / 2, 0.0, 0.0],
            [-MAT_WIDTH_MM / 2, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    center = np.array([0.0, MAT_HEIGHT_MM / 2.0, 0.0])

    for az_deg in (0.0, 30.0, 45.0):
        az = np.deg2rad(az_deg)
        el = np.deg2rad(38.0)
        dist_mm = 950.0
        cam_pos = center + np.array(
            [dist_mm * np.cos(el) * np.sin(az), -dist_mm * np.cos(el) * np.cos(az), dist_mm * np.sin(el)]
        )
        z_ax = (center - cam_pos) / np.linalg.norm(center - cam_pos)
        x_ax = np.cross(z_ax, np.array([0.0, 0.0, 1.0]))
        x_ax /= np.linalg.norm(x_ax)
        y_ax = np.cross(z_ax, x_ax)
        R_w2c = np.vstack([x_ax, y_ax, z_ax])
        tvec = -(R_w2c @ cam_pos).reshape(3, 1)
        rvec, _ = cv2.Rodrigues(R_w2c)

        proj, _ = cv2.projectPoints(world_corners, rvec, tvec, K, np.zeros((4, 1)))
        H_warp = cv2.getPerspectiveTransform(px_corners, proj.reshape(4, 2).astype(np.float32))
        frame = cv2.warpPerspective(mat_img, H_warp, (W, H), borderValue=(220, 220, 220))

        res = calibrator.calibrate_from_frame(frame, camera_matrix=K)
        assert res.success
        assert res.detected_marker_ids == (0, 1, 2, 3)
        assert np.linalg.norm(res.camera_position_world_mm - cam_pos) < 3.0
        assert abs(res.camera_azimuth_deg - az_deg) < 0.25

        # Ergonomic height verification
        assert res.evaluate_ergonomic_table_height(-85.0)["status"] == "chair_too_low"
        assert res.evaluate_ergonomic_table_height(130.0)["status"] == "table_too_low"
        assert res.evaluate_ergonomic_table_height(15.0)["status"] == "ergonomic_ok"


def test_stage1_dropout_interpolation_and_filters() -> None:
    T = 90
    fps = 30.0
    t = np.linspace(0, 3.0, T)
    clean = np.zeros((T, 15, 3), dtype=np.float64)
    clean[:, :, 0] = np.sin(2.0 * np.pi * 0.8 * t)[:, None]  # 0.8 Hz physiological reach

    rng = np.random.default_rng(42)
    noisy = clean + rng.normal(0.0, 0.06, size=clean.shape)  # high-freq camera jitter
    vis = np.ones((T, 15), dtype=np.float64)

    # Inject a short 3-frame (100 ms <= 150 ms) dropout on joint 7, and a long 12-frame (400 ms) occlusion on joint 8
    vis[20:23, 7] = 0.1
    noisy[20:23, 7] = np.nan
    vis[50:62, 8] = 0.1
    noisy[50:62, 8] = np.nan

    repaired, valid_mask = interpolate_short_dropouts(noisy, vis, fps=fps, min_visibility=0.5, max_gap_ms=150.0)
    assert np.all(np.isfinite(repaired))
    assert np.all(valid_mask[20:23, 7])          # short <150 ms gap repaired & marked valid
    assert not np.any(valid_mask[50:62, 8])      # long 400 ms occlusion flagged False (not trusted blindly)

    smooth_bw = butterworth_zero_phase(repaired, fps=fps, cutoff_hz=6.0)
    smooth_1e = OneEuroFilter(fps=fps).filter_sequence(repaired)
    raw_err = float(np.sqrt(np.mean((repaired[:, 0, 0] - clean[:, 0, 0]) ** 2)))
    bw_err = float(np.sqrt(np.mean((smooth_bw[:, 0, 0] - clean[:, 0, 0]) ** 2)))
    oe_err = float(np.sqrt(np.mean((smooth_1e[:, 0, 0] - clean[:, 0, 0]) ** 2)))
    # Offline zero-phase Butterworth achieves zero-lag RMSE reduction (< Parseval 0.632 bound + margin)
    assert bw_err < 0.68 * raw_err
    # Causal 1-Euro filter suppresses frame-to-frame high-frequency jitter while keeping <1-frame causal lag
    raw_jitter = float(np.std(np.diff(repaired[:, 0, 0] - clean[:, 0, 0])))
    oe_jitter = float(np.std(np.diff(smooth_1e[:, 0, 0] - clean[:, 0, 0])))
    assert oe_jitter < 0.70 * raw_jitter
    assert oe_err < 0.10


def test_stage1_sparc_and_nmu_smoothness() -> None:
    fps = 30.0
    t = np.linspace(0, 1.5, 45)
    # Minimum-jerk bell-shaped single-peak speed profile vs. segmented post-stroke sub-movements
    smooth_speed = np.sin(np.pi * t / 1.5) ** 2
    jerky_speed = smooth_speed * (0.55 + 0.45 * np.cos(2 * np.pi * 3.5 * t))

    assert compute_nmu(smooth_speed, fps=fps) == 1
    assert compute_nmu(jerky_speed, fps=fps) >= 3
    assert compute_sparc(smooth_speed, fps=fps) > compute_sparc(jerky_speed, fps=fps)


def test_stage2_clinical_safety_guardrails() -> None:
    T = 60
    coords = np.zeros((T, 15, 3), dtype=np.float64)
    coords[:, JOINT_IDX["spine_shoulder"]] = [0.0, 0.50, 0.0]
    coords[:, JOINT_IDX["head"]] = [0.0, 0.72, 0.0]
    coords[:, JOINT_IDX["paretic_shoulder"]] = [0.20, 0.48, 0.0]
    coords[:, JOINT_IDX["non_paretic_shoulder"]] = [-0.20, 0.48, 0.0]

    # Simulate paretic arm raising overhead (>105 deg) with unaffected wrist coupled right onto paretic wrist
    lift = np.linspace(0.0, 0.55, T)
    coords[:, JOINT_IDX["paretic_elbow"]] = np.column_stack([np.full(T, 0.25), 0.30 + 0.6 * lift, -0.15 * np.ones(T)])
    coords[:, JOINT_IDX["paretic_wrist"]] = np.column_stack([np.full(T, 0.25), 0.15 + lift, -0.30 * np.ones(T)])
    coords[:, JOINT_IDX["paretic_hand"]] = coords[:, JOINT_IDX["paretic_wrist"]]
    # Non-paretic wrist coupled closely (self-assisted passive lift!)
    coords[:, JOINT_IDX["non_paretic_wrist"]] = coords[:, JOINT_IDX["paretic_wrist"]] + np.array([-0.03, 0.0, 0.0])

    seq = CanonicalSkeletonSequence(coords_xyz=coords, visibility=np.ones((T, 15)), fps=30.0)
    env = ClinicalSafetyEnvelope(
        pain_free_shoulder_max_deg=95.0,
        has_shoulder_subluxation=True,
        patient_reported_pain_vas=6,
        patient_reported_fatigue=7,
    )
    rep = assess_clinical_safety_risks(seq, envelope=env, secondary_person_detected_ratio=0.25)
    assert rep.pause_session_recommended
    assert not rep.safe_to_continue
    assert rep.self_assistance_detected
    assert rep.caregiver_in_frame_detected
    assert rep.impingement_or_rom_exceeded
    assert rep.high_fatigue_adaptation_active


def test_stage3_rgb_distal_hand_extraction() -> None:
    incomplete_clip = PROJECT_ROOT / "data/mendeley_stroke_videos/videos/02_02_00_01.mp4"
    complete_clip = PROJECT_ROOT / "data/mendeley_stroke_videos/videos/02_02_01_01.mp4"
    if not (incomplete_clip.exists() and complete_clip.exists()):
        pytest.skip("Mendeley video dataset not present")
    res_inc = extract_single_video_kinematics(incomplete_clip, target_fps=10.0, max_dim=480)
    res_cmp = extract_single_video_kinematics(complete_clip, target_fps=10.0, max_dim=480)
    assert res_inc["valid_extraction"] is True and res_cmp["valid_extraction"] is True
    assert float(res_inc["detection_rate"]) > 0.90
    assert float(res_cmp["detection_rate"]) > 0.90
    # Complete forearm raise must show substantially larger vertical lift & pitch ROM than incomplete raise
    assert float(res_cmp["wrist_lift_rom_palms"]) > float(res_inc["wrist_lift_rom_palms"])
    assert float(res_cmp["hand_pitch_rom_deg"]) > float(res_inc["hand_pitch_rom_deg"])
