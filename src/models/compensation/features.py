"""
Anatomical + Sliding-Window Temporal Feature Extraction for Compensation Detection
==================================================================================
Extracts 28 biomechanically grounded, torso-normalized features per frame (instantaneous
joint/posture displacements + 0.5-second temporal context statistics) so classifiers
generalize across body sizes, left/right hemiparesis, and Kinect vs. MediaPipe cameras.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d

from kinematics.biomarkers import compute_framewise_angles
from kinematics.canonical import JOINT_IDX, CanonicalSkeletonSequence

COMPENSATION_FEATURE_NAMES: tuple[str, ...] = (
    # Upper-body table-safe posture & 3D head/sternum/shoulder kinematics (no reliance on occluded pelvis)
    "paretic_elbow_ext_deg",
    "paretic_shoulder_elev_deg",
    "trunk_forward_lean_deg",
    "trunk_lateral_tilt_deg",
    "trunk_total_lean_deg",
    "trunk_axial_rotation_deg",
    "shoulder_hike_deg",
    "p_sh_local_elev",
    "elbow_flare_height",
    "trunk_disp",
    "paretic_wrist_disp",
    "instant_tci",
    "spine_sh_dx",
    "spine_sh_dy",
    "spine_sh_dz",
    "head_dx",
    "head_dy",
    "head_dz",
    "paretic_sh_dy",
    "paretic_sh_dz",
    "non_paretic_sh_dy",
    "non_paretic_sh_dz",
    "sh_z_asymmetry",
    "sh_y_asymmetry",
    # Sliding-window (~0.5 s) temporal context features
    "win_mean_fwd_lean",
    "win_mean_axial_rot",
    "win_mean_sh_hike",
    "win_mean_trunk_disp",
    "win_mean_tci",
    "win_mean_head_dz",
    "win_mean_spine_dz",
    "win_mean_sh_y_asym",
    "win_mean_sh_z_asym",
    "win_mean_wrist_speed",
)


def extract_compensation_features(
    seq: CanonicalSkeletonSequence,
    baseline_frames: int = 8,
    window_sec: float = 0.5,
) -> np.ndarray:
    """
    Return (T, 34) float32 feature matrix for a conditioned CanonicalSkeletonSequence.
    Prioritizes upper-torso (head, spine_shoulder, bilateral acromia, elbows, wrists)
    so seated tabletop occlusion of hips/pelvis does not degrade accuracy.
    """
    norm_seq = seq.normalize_to_torso_frame(baseline_frames=baseline_frames) if not seq.is_torso_normalized else seq
    f = compute_framewise_angles(norm_seq, baseline_frames=baseline_frames)
    c = norm_seq.coords_xyz
    T = c.shape[0]
    n_base = min(max(1, baseline_frames), T)

    spine_sh = c[:, JOINT_IDX["spine_shoulder"]]
    head = c[:, JOINT_IDX["head"]]
    p_sh = c[:, JOINT_IDX["paretic_shoulder"]]
    np_sh = c[:, JOINT_IDX["non_paretic_shoulder"]]

    rest_spine = np.median(spine_sh[:n_base], axis=0)
    rest_head = np.median(head[:n_base], axis=0)
    rest_psh = np.median(p_sh[:n_base], axis=0)
    rest_npsh = np.median(np_sh[:n_base], axis=0)

    spine_delta = spine_sh - rest_spine
    head_delta = head - rest_head
    psh_delta = p_sh - rest_psh
    npsh_delta = np_sh - rest_npsh

    sh_z_asym = (p_sh[:, 2] - np_sh[:, 2]) - float(rest_psh[2] - rest_npsh[2])
    sh_y_asym = (p_sh[:, 1] - np_sh[:, 1]) - float(rest_psh[1] - rest_npsh[1])
    instant_tci = f["trunk_disp"] / np.maximum(f["paretic_wrist_disp"], 0.08)

    win = max(3, int(round(window_sec * norm_seq.fps)))
    if win % 2 == 0:
        win += 1

    def w_mean(arr: np.ndarray) -> np.ndarray:
        return uniform_filter1d(arr.astype(np.float64), size=win, mode="nearest")

    feats = np.column_stack(
        [
            f["paretic_elbow_ext_deg"],
            f["paretic_shoulder_elev_deg"],
            f["trunk_forward_lean_deg"],
            f["trunk_lateral_tilt_deg"],
            f["trunk_total_lean_deg"],
            f["trunk_axial_rotation_deg"],
            f["shoulder_hike_deg"],
            f["p_sh_local_elev"],
            f["elbow_flare_height"],
            f["trunk_disp"],
            f["paretic_wrist_disp"],
            instant_tci,
            spine_delta[:, 0],
            spine_delta[:, 1],
            spine_delta[:, 2],
            head_delta[:, 0],
            head_delta[:, 1],
            head_delta[:, 2],
            psh_delta[:, 1],
            psh_delta[:, 2],
            npsh_delta[:, 1],
            npsh_delta[:, 2],
            sh_z_asym,
            sh_y_asym,
            w_mean(f["trunk_forward_lean_deg"]),
            w_mean(np.abs(f["trunk_axial_rotation_deg"])),
            w_mean(f["shoulder_hike_deg"]),
            w_mean(f["trunk_disp"]),
            w_mean(instant_tci),
            w_mean(head_delta[:, 2]),
            w_mean(spine_delta[:, 2]),
            w_mean(sh_y_asym),
            w_mean(sh_z_asym),
            w_mean(f["paretic_wrist_speed"]),
        ]
    )
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
