"""
Stage 3A: Monocular RGB Distal Hand, Wrist & Forearm Kinematics Extractor
=========================================================================
Uses MediaPipe 21-Keypoint HandLandmarker (RunningMode.VIDEO) on upright
close-up tabletop stroke rehabilitation videos (Mendeley 491 RGB dataset:
  - Exercise 01: Tabletop water-bottle grasp & lift
  - Exercise 02: Tabletop forearm flexion / raise
  - Exercise 03: Tabletop wrist flexion / extension over support
  - Exercise 04: Tabletop finger opening / closing (grasp & release)
)

Extracts distance-invariant anatomical kinematics normalized by palm length
(||Middle_MCP(9) - Wrist(0)||), filtered via Stage 1 zero-phase Butterworth
smoothing, plus SRRR smoothness (SPARC & NMU) and bilateral two-hand detection.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from scipy.interpolate import interp1d

from data.loaders import DATA_ROOT, list_mendeley_stroke_videos
from kinematics.biomarkers import compute_nmu, compute_sparc
from kinematics.filtering import butterworth_zero_phase

PROJECT_ROOT = DATA_ROOT.parent
HAND_MODEL_PATH = PROJECT_ROOT / "models" / "mediapipe" / "hand_landmarker.task"
EPS = 1e-8


def _resize_max_dim(frame_bgr: np.ndarray, max_dim: int = 480) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return frame_bgr
    scale = max_dim / float(longest)
    return cv2.resize(frame_bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)


def _fill_missing_1d(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float64).copy()
    valid = np.isfinite(x)
    if np.all(valid):
        return x
    idx = np.where(valid)[0]
    if len(idx) == 0:
        return np.zeros_like(x)
    if len(idx) == 1:
        return np.full_like(x, x[idx[0]])
    t = np.arange(len(x), dtype=np.float64)
    fn = interp1d(t[idx], x[idx], kind="linear", bounds_error=False, fill_value=(x[idx[0]], x[idx[-1]]))
    x[~valid] = fn(t[~valid])
    return x


def _fill_missing_nd(arr: np.ndarray) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64).copy()
    flat = out.reshape(out.shape[0], -1)
    for col in range(flat.shape[1]):
        flat[:, col] = _fill_missing_1d(flat[:, col])
    return flat.reshape(out.shape)


def _angle_deg_3d(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Interior angle at vertex b (degrees) for arrays of shape (T, 3)."""
    v1 = a - b
    v2 = c - b
    u1 = v1 / np.maximum(np.linalg.norm(v1, axis=-1, keepdims=True), EPS)
    u2 = v2 / np.maximum(np.linalg.norm(v2, axis=-1, keepdims=True), EPS)
    return np.rad2deg(np.arccos(np.clip(np.sum(u1 * u2, axis=-1), -1.0, 1.0)))


def extract_single_video_kinematics(
    video_path: Path | str,
    target_fps: float = 10.0,
    max_dim: int = 480,
    hand_model_path: Path = HAND_MODEL_PATH,
) -> dict[str, object]:
    """
    Extract 21-keypoint 2D + 3D world distal hand/wrist/forearm kinematics from
    a tabletop monocular RGB rehabilitation video clip.
    """
    vpath = Path(video_path)
    cap = cv2.VideoCapture(str(vpath))
    raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if raw_fps <= 1.0 or raw_fps > 240.0:
        raw_fps = 30.0
    stride = max(1, int(round(raw_fps / target_fps)))
    eff_fps = raw_fps / stride

    opts = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(hand_model_path)),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.22,
        min_hand_presence_confidence=0.22,
        min_tracking_confidence=0.22,
    )

    lm2d_px_seq: list[np.ndarray] = []   # (T, 21, 2) in resized pixel coords (x right, y up!)
    lm2d_norm_seq: list[np.ndarray] = [] # (T, 21, 2) normalized [0, 1]
    world_seq: list[np.ndarray] = []     # (T, 21, 3) 3D world coords in meters
    sampled_frames = 0
    detected_frames = 0
    two_hand_frames = 0
    frame_idx = 0
    last_ts_ms = -1
    img_h, img_w = 480, 270

    with mp_vision.HandLandmarker.create_from_options(opts) as hl:
        while True:
            ok, frm = cap.read()
            if not ok or frm is None:
                break
            if frame_idx % stride != 0:
                frame_idx += 1
                continue

            rz = _resize_max_dim(frm, max_dim=max_dim)
            img_h, img_w = rz.shape[:2]
            rgb = cv2.cvtColor(rz, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            ts_ms = int(round((frame_idx / raw_fps) * 1000.0))
            if ts_ms <= last_ts_ms:
                ts_ms = last_ts_ms + 1
            last_ts_ms = ts_ms

            res = hl.detect_for_video(mp_img, ts_ms)
            sampled_frames += 1

            if res.hand_landmarks and res.hand_world_landmarks:
                detected_frames += 1
                if len(res.hand_landmarks) > 1:
                    two_hand_frames += 1
                # Select primary exercising hand (highest detection score, index 0)
                lm = res.hand_landmarks[0]
                wl = res.hand_world_landmarks[0]
                pts_norm = np.array([[p.x, p.y] for p in lm], dtype=np.float64)
                # Convert pixel Y to +UP so upward lifting is positive!
                pts_px = np.column_stack([pts_norm[:, 0] * img_w, (1.0 - pts_norm[:, 1]) * img_h])
                pts_w = np.array([[p.x, -p.y, p.z] for p in wl], dtype=np.float64)
                lm2d_norm_seq.append(pts_norm)
                lm2d_px_seq.append(pts_px)
                world_seq.append(pts_w)
            else:
                lm2d_norm_seq.append(np.full((21, 2), np.nan, dtype=np.float64))
                lm2d_px_seq.append(np.full((21, 2), np.nan, dtype=np.float64))
                world_seq.append(np.full((21, 3), np.nan, dtype=np.float64))

            frame_idx += 1
    cap.release()

    if detected_frames < 5:
        return {
            "valid_extraction": False,
            "sampled_frames": sampled_frames,
            "detected_frames": detected_frames,
            "detection_rate": round(detected_frames / max(1, sampled_frames), 4),
        }

    # Repair brief dropouts and apply Stage 1 zero-phase Butterworth filter (fc = 4.0 Hz at 10 Hz sampling)
    fc = min(4.0, 0.42 * eff_fps)
    px_arr = butterworth_zero_phase(_fill_missing_nd(np.stack(lm2d_px_seq, axis=0)), fps=eff_fps, cutoff_hz=fc)
    norm_arr = butterworth_zero_phase(_fill_missing_nd(np.stack(lm2d_norm_seq, axis=0)), fps=eff_fps, cutoff_hz=fc)
    w_arr = butterworth_zero_phase(_fill_missing_nd(np.stack(world_seq, axis=0)), fps=eff_fps, cutoff_hz=fc)

    T = px_arr.shape[0]
    dt = 1.0 / max(eff_fps, 1.0)
    n_base = min(5, max(1, T // 10))

    # 1. Anatomical palm-length scale (pixels & 3D meters) for camera-distance invariance
    palm_px_series = np.linalg.norm(px_arr[:, 9] - px_arr[:, 0], axis=-1)
    palm_px_scale = max(float(np.median(palm_px_series)), 10.0)
    palm_3d_series = np.maximum(np.linalg.norm(w_arr[:, 9] - w_arr[:, 0], axis=-1), 0.03)

    # 2. Wrist & Hand Center Trajectory (in anatomical palm units & normalized image height)
    wrist_px = px_arr[:, 0]
    mcp9_px = px_arr[:, 9]
    hand_center_px = 0.5 * (wrist_px + mcp9_px)

    rest_wrist = np.median(wrist_px[:n_base], axis=0)
    wrist_dx_palms = (wrist_px[:, 0] - rest_wrist[0]) / palm_px_scale
    wrist_dy_palms = (wrist_px[:, 1] - rest_wrist[1]) / palm_px_scale  # +UP!
    wrist_disp_palms = np.hypot(wrist_dx_palms, wrist_dy_palms)

    hand_dy_palms = (hand_center_px[:, 1] - np.median(hand_center_px[:n_base, 1])) / palm_px_scale
    wrist_y_img = 1.0 - norm_arr[:, 0, 1]  # +UP in [0, 1]
    hand_y_img = 1.0 - norm_arr[:, 9, 1]

    # Tip vertical excursion (sensitive to wrist flexion/extension & finger lift over book edge!)
    mid_tip_px = px_arr[:, 12]
    tip_dy_palms = (mid_tip_px[:, 1] - np.median(mid_tip_px[:n_base, 1])) / palm_px_scale
    tip_minus_wrist_dy_palms = (mid_tip_px[:, 1] - wrist_px[:, 1]) / palm_px_scale

    # 3. Hand / Wrist Pitch Angle in Sagittal Image Plane (Wrist 0 -> Middle MCP 9 & Middle Tip 12)
    palm_vec = mcp9_px - wrist_px
    hand_pitch_deg = np.rad2deg(np.arctan2(palm_vec[:, 1], np.abs(palm_vec[:, 0]) + EPS))
    tip_vec = mid_tip_px - wrist_px
    full_hand_pitch_deg = np.rad2deg(np.arctan2(tip_vec[:, 1], np.abs(tip_vec[:, 0]) + EPS))

    rest_pitch = float(np.median(hand_pitch_deg[:n_base]))
    pitch_delta_deg = hand_pitch_deg - rest_pitch

    # 3D Forearm Pronation/Supination Roll (palm normal orientation in 3D world space)
    v_palm_3d = w_arr[:, 9] - w_arr[:, 0]
    v_width_3d = w_arr[:, 5] - w_arr[:, 17]
    palm_normal = np.cross(v_palm_3d, v_width_3d)
    palm_normal /= np.maximum(np.linalg.norm(palm_normal, axis=-1, keepdims=True), EPS)
    forearm_roll_deg = np.rad2deg(np.arctan2(palm_normal[:, 1], np.hypot(palm_normal[:, 0], palm_normal[:, 2]) + EPS))

    # 4. Fine Finger Extension, PIP Angles, Grasp Aperture & Splay (21-keypoint 3D world landmarks)
    # Normalized fingertip-to-wrist reach for Index(8), Middle(12), Ring(16), Pinky(20)
    tip_reaches = []
    for tip_id in (8, 12, 16, 20):
        d = np.linalg.norm(w_arr[:, tip_id] - w_arr[:, 0], axis=-1) / palm_3d_series
        tip_reaches.append(d)
    tip_reaches_arr = np.column_stack(tip_reaches)
    finger_open_mean = np.mean(tip_reaches_arr, axis=1)
    index_open = tip_reaches_arr[:, 0]
    pinky_open = tip_reaches_arr[:, 3]

    # PIP joint extension angles across 4 fingers: (MCP, PIP, TIP) -> 180 deg = straight extended, <90 deg = flexed fist
    pip_angles = [
        _angle_deg_3d(w_arr[:, mcp], w_arr[:, pip], w_arr[:, tip])
        for mcp, pip, tip in ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20))
    ]
    pip_ext_mean_deg = np.mean(np.column_stack(pip_angles), axis=1)

    # Thumb-to-index cylindrical/pinch aperture & fingertip spread (index-to-pinky)
    thumb_index_aperture = np.linalg.norm(w_arr[:, 4] - w_arr[:, 8], axis=-1) / palm_3d_series
    finger_splay = np.linalg.norm(w_arr[:, 8] - w_arr[:, 20], axis=-1) / palm_3d_series

    # 5. Velocities, Stage 1 SPARC Smoothness, NMU & Temporal Completion Metrics
    wrist_vel = np.gradient(np.column_stack([wrist_dx_palms, wrist_dy_palms]), dt, axis=0)
    wrist_speed = np.linalg.norm(wrist_vel, axis=-1)
    pitch_speed = np.abs(np.gradient(hand_pitch_deg, dt))
    finger_open_speed = np.abs(np.gradient(finger_open_mean, dt))

    wrist_sparc = compute_sparc(wrist_speed, fps=eff_fps, fc=min(8.0, 0.45 * eff_fps))
    wrist_nmu = compute_nmu(wrist_speed, fps=eff_fps)
    pitch_sparc = compute_sparc(pitch_speed, fps=eff_fps, fc=min(8.0, 0.45 * eff_fps))
    pitch_nmu = compute_nmu(pitch_speed, fps=eff_fps)

    # Combined normalized excursion envelope for timing & hold ratios
    comb_exc = (
        (wrist_disp_palms / (np.max(wrist_disp_palms) + EPS))
        + (np.abs(pitch_delta_deg) / (np.max(np.abs(pitch_delta_deg)) + EPS))
        + (np.abs(finger_open_mean - np.median(finger_open_mean[:n_base])) / (np.ptp(finger_open_mean) + EPS))
    ) / 3.0
    peak_idx = int(np.argmax(comb_exc))
    peak_timing_ratio = peak_idx / max(1, T - 1)
    hold_near_peak_ratio = float(np.mean(comb_exc >= 0.75 * float(np.max(comb_exc))))
    end_pitch_return_err = abs(float(np.median(hand_pitch_deg[-n_base:])) - rest_pitch)
    end_wrist_return_err = float(np.median(wrist_disp_palms[-n_base:]))

    return {
        "valid_extraction": True,
        "sampled_frames": sampled_frames,
        "detected_frames": detected_frames,
        "detection_rate": round(detected_frames / max(1, sampled_frames), 4),
        "duration_sec": round(T / max(eff_fps, 1.0), 3),
        "two_hands_detected_ratio": round(two_hand_frames / max(1, detected_frames), 4),
        # Lift & Forearm Excursion (Distance-Invariant Palm Units + Normalized Frame)
        "wrist_lift_rom_palms": round(float(np.percentile(wrist_dy_palms, 98) - np.percentile(wrist_dy_palms, 2)), 4),
        "wrist_lift_peak_palms": round(float(np.percentile(wrist_dy_palms, 98)), 4),
        "hand_lift_rom_palms": round(float(np.percentile(hand_dy_palms, 98) - np.percentile(hand_dy_palms, 2)), 4),
        "wrist_lift_rom_img": round(float(np.percentile(wrist_y_img, 98) - np.percentile(wrist_y_img, 2)), 4),
        "hand_lift_rom_img": round(float(np.percentile(hand_y_img, 98) - np.percentile(hand_y_img, 2)), 4),
        "wrist_x_rom_palms": round(float(np.percentile(wrist_dx_palms, 98) - np.percentile(wrist_dx_palms, 2)), 4),
        "wrist_disp_p95_palms": round(float(np.percentile(wrist_disp_palms, 95)), 4),
        "wrist_disp_mean_palms": round(float(np.mean(wrist_disp_palms)), 4),
        "wrist_total_path_palms": round(float(np.sum(wrist_speed) * dt), 4),
        "tip_lift_rom_palms": round(float(np.percentile(tip_dy_palms, 98) - np.percentile(tip_dy_palms, 2)), 4),
        "tip_minus_wrist_dy_rom_palms": round(
            float(np.percentile(tip_minus_wrist_dy_palms, 98) - np.percentile(tip_minus_wrist_dy_palms, 2)), 4
        ),
        "tip_minus_wrist_dy_max_palms": round(float(np.percentile(tip_minus_wrist_dy_palms, 98)), 4),
        "tip_minus_wrist_dy_min_palms": round(float(np.percentile(tip_minus_wrist_dy_palms, 2)), 4),
        # Wrist Flexion/Extension & Forearm Roll
        "hand_pitch_max_deg": round(float(np.percentile(hand_pitch_deg, 98)), 2),
        "hand_pitch_min_deg": round(float(np.percentile(hand_pitch_deg, 2)), 2),
        "hand_pitch_rom_deg": round(float(np.percentile(hand_pitch_deg, 98) - np.percentile(hand_pitch_deg, 2)), 2),
        "hand_pitch_mean_deg": round(float(np.mean(hand_pitch_deg)), 2),
        "hand_pitch_std_deg": round(float(np.std(hand_pitch_deg)), 2),
        "full_hand_pitch_max_deg": round(float(np.percentile(full_hand_pitch_deg, 98)), 2),
        "full_hand_pitch_min_deg": round(float(np.percentile(full_hand_pitch_deg, 2)), 2),
        "full_hand_pitch_rom_deg": round(
            float(np.percentile(full_hand_pitch_deg, 98) - np.percentile(full_hand_pitch_deg, 2)), 2
        ),
        "pitch_delta_max_deg": round(float(np.percentile(pitch_delta_deg, 98)), 2),
        "pitch_delta_min_deg": round(float(np.percentile(pitch_delta_deg, 2)), 2),
        "forearm_roll_rom_deg": round(float(np.percentile(forearm_roll_deg, 98) - np.percentile(forearm_roll_deg, 2)), 2),
        "forearm_roll_std_deg": round(float(np.std(forearm_roll_deg)), 2),
        # Fine Finger Opening, PIP Extension & Grasp Aperture
        "finger_open_max": round(float(np.percentile(finger_open_mean, 98)), 4),
        "finger_open_min": round(float(np.percentile(finger_open_mean, 2)), 4),
        "finger_open_rom": round(float(np.percentile(finger_open_mean, 98) - np.percentile(finger_open_mean, 2)), 4),
        "finger_open_std": round(float(np.std(finger_open_mean)), 4),
        "index_open_rom": round(float(np.percentile(index_open, 98) - np.percentile(index_open, 2)), 4),
        "pinky_open_rom": round(float(np.percentile(pinky_open, 98) - np.percentile(pinky_open, 2)), 4),
        "pip_ext_max_deg": round(float(np.percentile(pip_ext_mean_deg, 98)), 2),
        "pip_ext_min_deg": round(float(np.percentile(pip_ext_mean_deg, 2)), 2),
        "pip_ext_rom_deg": round(float(np.percentile(pip_ext_mean_deg, 98) - np.percentile(pip_ext_mean_deg, 2)), 2),
        "pip_ext_mean_deg": round(float(np.mean(pip_ext_mean_deg)), 2),
        "thumb_index_ap_max": round(float(np.percentile(thumb_index_aperture, 98)), 4),
        "thumb_index_ap_min": round(float(np.percentile(thumb_index_aperture, 2)), 4),
        "thumb_index_ap_rom": round(
            float(np.percentile(thumb_index_aperture, 98) - np.percentile(thumb_index_aperture, 2)), 4
        ),
        "finger_splay_max": round(float(np.percentile(finger_splay, 98)), 4),
        "finger_splay_rom": round(float(np.percentile(finger_splay, 98) - np.percentile(finger_splay, 2)), 4),
        # Smoothness & Temporal Dynamics
        "wrist_sparc_smoothness": round(wrist_sparc, 4),
        "wrist_nmu_units": wrist_nmu,
        "wrist_peak_speed_palms_s": round(float(np.percentile(wrist_speed, 98)), 4),
        "wrist_mean_speed_palms_s": round(float(np.mean(wrist_speed)), 4),
        "pitch_sparc_smoothness": round(pitch_sparc, 4),
        "pitch_nmu_units": pitch_nmu,
        "pitch_peak_vel_deg_s": round(float(np.percentile(pitch_speed, 98)), 2),
        "finger_open_peak_vel": round(float(np.percentile(finger_open_speed, 98)), 4),
        "peak_timing_ratio": round(peak_timing_ratio, 4),
        "hold_near_peak_ratio": round(hold_near_peak_ratio, 4),
        "end_pitch_return_err_deg": round(end_pitch_return_err, 2),
        "end_wrist_return_err_palms": round(end_wrist_return_err, 4),
    }


def _init_worker() -> None:
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    os.environ["GLOG_minloglevel"] = "3"


def _process_record(args: tuple[str, str, str, bool, str]) -> dict[str, object]:
    fpath, sub_id, ex_id, is_comp, rep_id = args
    feats = extract_single_video_kinematics(Path(fpath), target_fps=10.0, max_dim=480)
    return {
        "filename": Path(fpath).name,
        "subject_id": sub_id,
        "exercise_id": ex_id,
        "is_complete": int(is_comp),
        "repetition_id": rep_id,
        **feats,
    }


def extract_all_mendeley_rgb_features(
    output_csv: Path | str = "data/processed/mendeley_rgb_hand_features.csv",
    max_workers: int = 6,
) -> pd.DataFrame:
    """Batch-extract 21-keypoint distal hand/wrist/forearm kinematics across all 491 RGB videos."""
    out_path = PROJECT_ROOT / output_csv
    out_path.parent.mkdir(parents=True, exist_ok=True)

    records = list_mendeley_stroke_videos()
    tasks = [
        (str(r.filepath), r.subject_id, r.exercise_id, r.is_complete, r.repetition_id)
        for r in records
    ]
    print(f"[Stage 3A] Extracting 21-keypoint distal hand kinematics across {len(tasks)} RGB videos ({max_workers} workers)...", flush=True)

    rows: list[dict[str, object]] = []
    done = 0
    with ProcessPoolExecutor(max_workers=max_workers, initializer=_init_worker) as pool:
        futs = [pool.submit(_process_record, t) for t in tasks]
        for fut in as_completed(futs):
            rows.append(fut.result())
            done += 1
            if done % 50 == 0 or done == len(tasks):
                print(f"  [Stage 3A] Processed {done}/{len(tasks)} RGB videos", flush=True)

    df = pd.DataFrame(rows).sort_values(["subject_id", "exercise_id", "is_complete", "repetition_id"]).reset_index(drop=True)
    df.to_csv(out_path, index=False)
    valid_cnt = int(df["valid_extraction"].sum())
    mean_det = float(df.loc[df["valid_extraction"] == True, "detection_rate"].mean())  # noqa: E712
    print(f"[Stage 3A] Saved {len(df)} records ({valid_cnt} valid; mean frame detection={mean_det:.1%}) -> {out_path}", flush=True)
    return df


if __name__ == "__main__":
    extract_all_mendeley_rgb_features()
