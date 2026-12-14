"""
Biomechanical Angles, Compensatory Postures & SRRR Smoothness Biomarkers
========================================================================
Computes clinically interpretable framewise and trial-summary metrics aligned
with the Second Stroke Recovery and Rehabilitation Roundtable (SRRR II):
  - Paretic Elbow Extension, Shoulder Elevation/Flexion, Elbow Abduction Flare
  - Post-Stroke Compensations: Sagittal Forward Trunk Lean, Frontal Trunk Tilt,
    Axial Shoulder-Hip Trunk Rotation, Acromion Elevation ("Shoulder Hiking"),
    Head-Drop Ratio, and Trunk Compensation Index (TCI)
  - Neuromotor Control Smoothness: Spectral Arc Length (SPARC; Balasubramanian 2015)
    and Number of Movement Units (NMU; Alt Murphy SALGOT Drinking Task standard)
  - Bilateral Interaction: Self-Assistance inter-wrist coupling & Bimanual AURA share
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.signal import find_peaks

from .canonical import JOINT_IDX, CanonicalSkeletonSequence

EPS = 1e-8


def _unit(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(norm, EPS)


def _angle_between_deg(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    u1 = _unit(v1)
    u2 = _unit(v2)
    cos_theta = np.clip(np.sum(u1 * u2, axis=-1), -1.0, 1.0)
    return np.rad2deg(np.arccos(cos_theta))


def compute_sparc(
    speed_profile: np.ndarray,
    fps: float = 30.0,
    padlevel: int = 4,
    fc: float = 10.0,
    amp_th: float = 0.05,
) -> float:
    """
    Spectral Arc Length (SPARC) movement smoothness (Balasubramanian et al., 2015).
    Returns negative arc length (values closer to 0 indicate smoother movement;
    more negative values indicate segmented, jerky post-stroke trajectories).
    """
    v = np.asarray(speed_profile, dtype=np.float64).reshape(-1)
    v = v[np.isfinite(v)]
    if len(v) < 6 or float(np.max(v)) < 1e-5:
        return 0.0

    nfft = int(2 ** (np.ceil(np.log2(len(v))) + padlevel))
    freqs = np.fft.rfftfreq(nfft, d=1.0 / max(fps, 1.0))
    mf = np.abs(np.fft.rfft(v, nfft))
    if mf[0] < EPS:
        return 0.0
    mf_norm = mf / mf[0]

    sel = np.where(freqs <= fc)[0]
    freqs_fc = freqs[sel]
    mf_fc = mf_norm[sel]

    above = np.where(mf_fc >= amp_th)[0]
    if len(above) < 2:
        return 0.0
    end_idx = above[-1] + 1
    f_sub = freqs_fc[:end_idx]
    m_sub = mf_fc[:end_idx]
    if len(f_sub) < 2 or f_sub[-1] <= EPS:
        return 0.0

    df = np.diff(f_sub) / f_sub[-1]
    dm = np.diff(m_sub)
    return float(-np.sum(np.sqrt(df ** 2 + dm ** 2)))


def compute_nmu(speed_profile: np.ndarray, fps: float = 30.0) -> int:
    """
    Number of Movement Units (NMU) following Alt Murphy et al. stroke kinematics:
    counts local speed peaks above 10% of vmax with prominence >= 10% of vmax
    and minimum inter-peak separation of ~150 ms.
    """
    v = np.asarray(speed_profile, dtype=np.float64).reshape(-1)
    v = v[np.isfinite(v)]
    if len(v) < 5:
        return 1
    vmax = float(np.max(v))
    if vmax < 1e-4:
        return 1
    min_dist = max(1, int(round(0.15 * fps)))
    peaks, _ = find_peaks(v, height=0.10 * vmax, prominence=0.10 * vmax, distance=min_dist)
    return max(1, int(len(peaks)))


def compute_framewise_angles(seq: CanonicalSkeletonSequence, baseline_frames: int = 8) -> dict[str, np.ndarray]:
    """
    Compute rich frame-by-frame biomechanical & compensatory feature trajectories (T,).
    Works identically on torso-normalized or metric canonical sequences.
    """
    c = seq.coords_xyz
    T = c.shape[0]
    n_base = min(max(1, baseline_frames), T)

    pelvis = c[:, JOINT_IDX["pelvis"]]
    spine_mid = c[:, JOINT_IDX["spine_mid"]]
    spine_sh = c[:, JOINT_IDX["spine_shoulder"]]
    head = c[:, JOINT_IDX["head"]]

    p_sh = c[:, JOINT_IDX["paretic_shoulder"]]
    p_el = c[:, JOINT_IDX["paretic_elbow"]]
    p_wr = c[:, JOINT_IDX["paretic_wrist"]]
    p_hd = c[:, JOINT_IDX["paretic_hand"]]
    p_th = c[:, JOINT_IDX["paretic_thumb"]]
    p_ix = c[:, JOINT_IDX["paretic_index"]]

    np_sh = c[:, JOINT_IDX["non_paretic_shoulder"]]
    np_el = c[:, JOINT_IDX["non_paretic_elbow"]]
    np_wr = c[:, JOINT_IDX["non_paretic_wrist"]]

    # 1. Trunk vector & resting trunk calibration
    trunk_vec = spine_sh - pelvis
    rest_trunk = np.median(trunk_vec[:n_base], axis=0)
    up_axis = np.array([0.0, 1.0, 0.0])

    # Sagittal forward trunk lean (leaning toward camera / table decreases Z -> -Z direction)
    # Relative to initial resting trunk pitch so static camera pitch doesn't create false lean!
    sag_pitch_deg = np.rad2deg(np.arctan2(-trunk_vec[:, 2], np.maximum(trunk_vec[:, 1], EPS)))
    rest_pitch_deg = float(np.median(sag_pitch_deg[:n_base]))
    trunk_forward_lean_deg = sag_pitch_deg - rest_pitch_deg

    # Frontal lateral trunk tilt (+ = leaning toward paretic side, - = leaning away toward non-paretic side)
    lat_tilt_deg = np.rad2deg(np.arctan2(trunk_vec[:, 0], np.maximum(trunk_vec[:, 1], EPS)))
    rest_lat_deg = float(np.median(lat_tilt_deg[:n_base]))
    trunk_lateral_tilt_deg = lat_tilt_deg - rest_lat_deg

    # Total 3D trunk angular deviation from resting trunk vector
    trunk_total_lean_deg = _angle_between_deg(trunk_vec, np.broadcast_to(rest_trunk, trunk_vec.shape))

    # 2. Axial trunk rotation (transverse XZ twist of inter-shoulder line relative to resting baseline)
    sh_line = p_sh - np_sh
    yaw_deg = np.rad2deg(np.arctan2(sh_line[:, 2], np.maximum(np.abs(sh_line[:, 0]), EPS)))
    rest_yaw_deg = float(np.median(yaw_deg[:n_base]))
    trunk_axial_rotation_deg = yaw_deg - rest_yaw_deg

    # 3. Shoulder elevation ("Shoulder Hiking")
    # Elevation angle of paretic acromion relative to spine_shoulder & non-paretic shoulder, minus resting asymmetry
    sh_tilt_deg = np.rad2deg(np.arctan2(p_sh[:, 1] - np_sh[:, 1], np.maximum(np.linalg.norm(sh_line[:, [0, 2]], axis=-1), EPS)))
    p_sh_local_elev = (p_sh[:, 1] - spine_sh[:, 1]) - float(np.median(p_sh[:n_base, 1] - spine_sh[:n_base, 1]))
    shoulder_hike_deg = sh_tilt_deg - float(np.median(sh_tilt_deg[:n_base]))

    # 4. Paretic & Non-Paretic Limb Joint Angles
    p_upper = p_el - p_sh
    p_fore = p_wr - p_el
    paretic_elbow_ext_deg = _angle_between_deg(p_sh - p_el, p_wr - p_el)  # 180 = straight, <90 = flexed
    paretic_shoulder_elev_deg = _angle_between_deg(-trunk_vec, p_upper)   # 0 = arm hanging down, 90 = horizontal, 180 = overhead

    np_upper = np_el - np_sh
    np_fore = np_wr - np_el
    non_paretic_elbow_ext_deg = _angle_between_deg(np_sh - np_el, np_wr - np_el)
    non_paretic_shoulder_elev_deg = _angle_between_deg(-trunk_vec, np_upper)

    # Elbow abduction "chicken-wing" flare: lateral/vertical elevation of elbow above shoulder-wrist chord
    sh_to_wr = _unit(p_wr - p_sh)
    proj_el = p_sh + np.sum((p_el - p_sh) * sh_to_wr, axis=-1, keepdims=True) * sh_to_wr
    elbow_perp = p_el - proj_el
    elbow_flare_height = elbow_perp[:, 1]

    # 5. Hand Aperture, Head-Drop & Bilateral Wrist Coupling
    hand_aperture = np.linalg.norm(p_th - p_ix, axis=-1)
    inter_wrist_dist = np.linalg.norm(p_wr - np_wr, axis=-1)
    hand_to_head_dist = np.linalg.norm(p_hd - head, axis=-1)
    head_vertical_drop = float(np.median(head[:n_base, 1])) - head[:, 1]

    # 6. Displacements & Velocities from resting baseline
    dt = 1.0 / max(seq.fps, 1.0)
    rest_spine_sh = np.median(spine_sh[:n_base], axis=0)
    rest_p_wr = np.median(p_wr[:n_base], axis=0)
    trunk_disp = np.linalg.norm(spine_sh - rest_spine_sh, axis=-1)
    paretic_wrist_disp = np.linalg.norm(p_wr - rest_p_wr, axis=-1)
    non_paretic_wrist_disp = np.linalg.norm(np_wr - np.median(np_wr[:n_base], axis=0), axis=-1)

    paretic_wrist_vel = np.gradient(p_wr, dt, axis=0)
    paretic_wrist_speed = np.linalg.norm(paretic_wrist_vel, axis=-1)
    non_paretic_wrist_speed = np.linalg.norm(np.gradient(np_wr, dt, axis=0), axis=-1)
    paretic_elbow_ang_vel = np.gradient(paretic_elbow_ext_deg, dt)
    paretic_elbow_ang_acc = np.gradient(paretic_elbow_ang_vel, dt)

    return {
        "paretic_elbow_ext_deg": paretic_elbow_ext_deg,
        "paretic_shoulder_elev_deg": paretic_shoulder_elev_deg,
        "non_paretic_elbow_ext_deg": non_paretic_elbow_ext_deg,
        "non_paretic_shoulder_elev_deg": non_paretic_shoulder_elev_deg,
        "trunk_forward_lean_deg": trunk_forward_lean_deg,
        "trunk_lateral_tilt_deg": trunk_lateral_tilt_deg,
        "trunk_total_lean_deg": trunk_total_lean_deg,
        "trunk_axial_rotation_deg": trunk_axial_rotation_deg,
        "shoulder_hike_deg": shoulder_hike_deg,
        "p_sh_local_elev": p_sh_local_elev,
        "elbow_flare_height": elbow_flare_height,
        "hand_aperture": hand_aperture,
        "inter_wrist_dist": inter_wrist_dist,
        "hand_to_head_dist": hand_to_head_dist,
        "head_vertical_drop": head_vertical_drop,
        "trunk_disp": trunk_disp,
        "paretic_wrist_disp": paretic_wrist_disp,
        "non_paretic_wrist_disp": non_paretic_wrist_disp,
        "paretic_wrist_speed": paretic_wrist_speed,
        "non_paretic_wrist_speed": non_paretic_wrist_speed,
        "paretic_elbow_ang_vel": paretic_elbow_ang_vel,
        "paretic_elbow_ang_acc": paretic_elbow_ang_acc,
    }


@dataclass(frozen=True)
class KinematicBiomarkerSummary:
    duration_sec: float
    paretic_shoulder_rom_deg: float
    paretic_shoulder_peak_deg: float
    paretic_elbow_rom_deg: float
    paretic_elbow_max_ext_deg: float
    peak_trunk_forward_lean_deg: float
    peak_trunk_lateral_tilt_deg: float
    peak_trunk_axial_rotation_deg: float
    peak_shoulder_hike_deg: float
    trunk_compensation_index: float
    head_drop_ratio: float
    sparc_smoothness: float
    nmu_movement_units: int
    peak_wrist_speed: float
    aura_paretic_use_share: float
    self_assisted_frame_ratio: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def summarize_trial_biomarkers(
    seq: CanonicalSkeletonSequence,
    self_assist_thresh_torso_units: float = 0.24,
) -> KinematicBiomarkerSummary:
    """Summarize a conditioned trial into clinically interpretable SRRR biomarkers."""
    norm_seq = seq.normalize_to_torso_frame() if not seq.is_torso_normalized else seq
    f = compute_framewise_angles(norm_seq)

    sh = f["paretic_shoulder_elev_deg"]
    el = f["paretic_elbow_ext_deg"]
    sh_rom = float(np.percentile(sh, 97) - np.percentile(sh, 3))
    el_rom = float(np.percentile(el, 97) - np.percentile(el, 3))

    # Trunk Compensation Index (TCI) evaluated around peak wrist excursion
    peak_wr_idx = int(np.argmax(f["paretic_wrist_disp"]))
    max_wr_disp = float(f["paretic_wrist_disp"][peak_wr_idx])
    trunk_at_peak = float(f["trunk_disp"][peak_wr_idx])
    tci = trunk_at_peak / max(max_wr_disp, 0.05)

    # Head-drop ratio when hand approaches upper workspace
    min_h2h_idx = int(np.argmin(f["hand_to_head_dist"]))
    head_drop = max(0.0, float(f["head_vertical_drop"][min_h2h_idx]))
    hand_lift = max(0.05, float(norm_seq.coords_xyz[min_h2h_idx, JOINT_IDX["paretic_hand"], 1] - norm_seq.coords_xyz[0, JOINT_IDX["paretic_hand"], 1]))
    head_drop_ratio = head_drop / (head_drop + hand_lift)

    # Active movement window for SPARC and NMU
    spd = f["paretic_wrist_speed"]
    vmax = float(np.max(spd))
    active = np.where(spd >= 0.08 * vmax)[0]
    spd_active = spd[active[0] : active[-1] + 1] if len(active) >= 6 else spd

    sparc = compute_sparc(spd_active, fps=norm_seq.fps)
    nmu = compute_nmu(spd_active, fps=norm_seq.fps)

    # Bimanual AURA (Affected-Arm Use Rate / Path Length Share)
    p_path = float(np.sum(spd))
    np_path = float(np.sum(f["non_paretic_wrist_speed"]))
    aura = p_path / max(p_path + np_path, EPS)

    # Self-assistance detection: both wrists coupled closely while paretic wrist is moving
    moving_mask = f["paretic_wrist_disp"] > 0.15
    if np.any(moving_mask):
        coupled = (f["inter_wrist_dist"][moving_mask] < self_assist_thresh_torso_units)
        self_assist_ratio = float(np.mean(coupled))
    else:
        self_assist_ratio = 0.0

    return KinematicBiomarkerSummary(
        duration_sec=round(norm_seq.num_frames / max(norm_seq.fps, 1.0), 3),
        paretic_shoulder_rom_deg=round(sh_rom, 2),
        paretic_shoulder_peak_deg=round(float(np.percentile(sh, 97)), 2),
        paretic_elbow_rom_deg=round(el_rom, 2),
        paretic_elbow_max_ext_deg=round(float(np.percentile(el, 97)), 2),
        peak_trunk_forward_lean_deg=round(float(np.percentile(f["trunk_forward_lean_deg"], 97)), 2),
        peak_trunk_lateral_tilt_deg=round(float(np.percentile(np.abs(f["trunk_lateral_tilt_deg"]), 97)), 2),
        peak_trunk_axial_rotation_deg=round(float(np.percentile(np.abs(f["trunk_axial_rotation_deg"]), 97)), 2),
        peak_shoulder_hike_deg=round(float(np.percentile(f["shoulder_hike_deg"], 97)), 2),
        trunk_compensation_index=round(tci, 4),
        head_drop_ratio=round(head_drop_ratio, 4),
        sparc_smoothness=round(sparc, 4),
        nmu_movement_units=nmu,
        peak_wrist_speed=round(vmax, 4),
        aura_paretic_use_share=round(aura, 4),
        self_assisted_frame_ratio=round(self_assist_ratio, 4),
    )
