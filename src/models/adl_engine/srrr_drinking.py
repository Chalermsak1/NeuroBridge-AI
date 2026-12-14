"""
Stage 4A: SRRR II Consensus 5-Phase 3D Drinking Task Segmenter & PrimSeq Metrics
================================================================================
Implements the international Stroke Recovery and Rehabilitation Roundtable (SRRR II)
standardized 3D Drinking Task kinematic analysis (Alt Murphy, Kwakkel, Levin, Krakauer)
plus NYU PrimSeq sequence-level Action Error Rate (AER) & Levenshtein Edit Score (ES).

Five Clinical Phases (plus Idle):
  0: IDLE               (hand resting on tabletop start pad)
  1: REACH              (paretic hand moving toward cup target)
  2: FORWARD_TRANSPORT  (lifting cup from table toward mouth/head)
  3: DRINK              (sustained cup-near-mouth dwell / drinking tilt)
  4: BACK_TRANSPORT     (lowering cup from mouth back to tabletop target)
  5: RETURN_HAND        (returning hand from cup back to start pad)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.ndimage import median_filter

from kinematics.biomarkers import compute_framewise_angles, compute_nmu, compute_sparc
from kinematics.canonical import JOINT_IDX, CanonicalSkeletonSequence

DRINKING_PHASE_NAMES: tuple[str, ...] = (
    "IDLE",
    "REACH",
    "FORWARD_TRANSPORT",
    "DRINK",
    "BACK_TRANSPORT",
    "RETURN_HAND",
)

EPS = 1e-8


def collapse_phase_sequence(frame_labels: np.ndarray) -> list[int]:
    """Run-length collapse framewise phase IDs into an ordered sequence of primitives."""
    arr = [int(x) for x in np.asarray(frame_labels).reshape(-1)]
    if not arr:
        return []
    seq = [arr[0]]
    for x in arr[1:]:
        if x != seq[-1]:
            seq.append(x)
    return seq


def levenshtein_distance(gt_seq: list[int], pred_seq: list[int]) -> int:
    """Minimum insertions, deletions, and substitutions between primitive sequences."""
    n, m = len(gt_seq), len(pred_seq)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if gt_seq[i - 1] == pred_seq[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[n][m]


def compute_primseq_metrics(gt_seq: list[int], pred_seq: list[int]) -> dict[str, float]:
    """
    NYU StrokeRehab / PrimSeq sequence evaluation metrics:
      - Edit Score (ES) in [0, 1]: 1 - L(G, P) / max(|G|, |P|)
      - Action Error Rate (AER) >= 0: L(G, P) / |G|
    """
    dist = levenshtein_distance(gt_seq, pred_seq)
    denom_es = max(len(gt_seq), len(pred_seq), 1)
    denom_aer = max(len(gt_seq), 1)
    return {
        "levenshtein_distance": float(dist),
        "edit_score": round(max(0.0, 1.0 - dist / denom_es), 4),
        "action_error_rate": round(dist / denom_aer, 4),
    }


@dataclass(frozen=True)
class SRRRDrinkingAnalysis:
    total_movement_time_sec: float
    phase_durations_sec: dict[str, float]
    primitive_sequence: tuple[str, ...]
    expected_sequence_edit_score: float
    peak_wrist_velocity: float
    time_to_peak_velocity_ratio: float
    sparc_smoothness: float
    nmu_total: int
    nmu_forward_transport: int
    trunk_displacement_mm: float
    peak_trunk_forward_lean_deg: float
    peak_shoulder_hike_deg: float
    head_drop_ratio: float
    shoulder_elbow_coordination_r: float
    paretic_shoulder_rom_deg: float
    paretic_elbow_rom_deg: float
    frame_phases: np.ndarray  # (T,) int in 0..5

    def to_summary_dict(self) -> dict[str, object]:
        d = asdict(self)
        d.pop("frame_phases", None)
        d["primitive_sequence"] = list(self.primitive_sequence)
        return d


def analyze_srrr_drinking_task(
    seq: CanonicalSkeletonSequence,
    torso_length_mm: float = 480.0,
    min_phase_sec: float = 0.20,
) -> SRRRDrinkingAnalysis:
    """
    Segment and quantify a canonical seated 3D Drinking Task trajectory according to
    SRRR II consensus metrics (Movement Time, Peak Velocity, TTPV, SPARC, NMU,
    Metric Trunk Displacement in mm, Head-Drop Ratio, and Shoulder-Elbow Coordination).
    """
    norm_seq = seq.normalize_to_torso_frame() if not seq.is_torso_normalized else seq
    f = compute_framewise_angles(norm_seq)
    c = norm_seq.coords_xyz
    T = c.shape[0]
    fps = max(norm_seq.fps, 1.0)
    dt = 1.0 / fps
    n_base = min(8, max(1, T // 12))

    wrist = c[:, JOINT_IDX["paretic_wrist"]]
    head = c[:, JOINT_IDX["head"]]
    spine_sh = c[:, JOINT_IDX["spine_shoulder"]]

    rest_wrist = np.median(wrist[:n_base], axis=0)
    wrist_disp = f["paretic_wrist_disp"]
    wrist_speed = f["paretic_wrist_speed"]
    wrist_lift_y = wrist[:, 1] - float(rest_wrist[1])
    h2h_dist = f["hand_to_head_dist"]

    # Anchor the DRINK phase cleanly around minimum hand-to-head distance (peak mouth proximity)
    min_h2h_idx = int(np.argmin(h2h_dist))
    min_h2h = float(h2h_dist[min_h2h_idx])
    rest_h2h = float(np.median(h2h_dist[:n_base]))
    h2h_range = max(rest_h2h - min_h2h, 0.05)

    # Active movement threshold: 8% of peak wrist speed or >12% of peak wrist displacement
    vmax = max(float(np.max(wrist_speed)), 1e-4)
    dmax = max(float(np.max(wrist_disp)), 1e-4)
    active_mask = (wrist_speed >= 0.08 * vmax) | (wrist_disp >= 0.15 * dmax)
    active_idx = np.where(active_mask)[0]
    start_move = int(active_idx[0]) if len(active_idx) > 0 else 0
    end_move = int(active_idx[-1]) if len(active_idx) > 0 else T - 1

    # Identify DRINK dwell window where hand is within lowest 18% of hand-to-head approach range
    near_mouth = h2h_dist <= (min_h2h + 0.18 * h2h_range)
    # Contiguous run containing min_h2h_idx
    drink_start = min_h2h_idx
    while drink_start > start_move and near_mouth[drink_start - 1]:
        drink_start -= 1
    drink_end = min_h2h_idx
    while drink_end < end_move and near_mouth[drink_end + 1]:
        drink_end += 1

    # Separate REACH (horizontal reach on table to cup) vs FORWARD_TRANSPORT (lifting cup toward mouth)
    # Transition occurs when wrist begins ascending (>20% of total vertical lift) prior to drink_start
    max_lift = max(float(np.max(wrist_lift_y)), 0.05)
    pre_lift_candidates = np.where(wrist_lift_y[start_move : max(start_move + 1, drink_start)] >= 0.20 * max_lift)[0]
    if len(pre_lift_candidates) > 0:
        grasp_lift_idx = start_move + int(pre_lift_candidates[0])
    else:
        grasp_lift_idx = start_move + max(1, (drink_start - start_move) // 2)
    grasp_lift_idx = min(max(grasp_lift_idx, start_move + 1), max(start_move + 1, drink_start - 1))

    # Separate BACK_TRANSPORT (lowering cup back to table) vs RETURN_HAND (retracting hand to start pad)
    post_seg = wrist_lift_y[min(drink_end + 1, T - 1) : end_move + 1]
    post_drop_candidates = np.where(post_seg <= 0.22 * max_lift)[0]
    if len(post_drop_candidates) > 0:
        release_idx = min(drink_end + 1, T - 1) + int(post_drop_candidates[0])
    else:
        release_idx = drink_end + max(1, (end_move - drink_end) // 2)
    release_idx = min(max(release_idx, drink_end + 1), max(drink_end + 1, end_move))

    phases = np.zeros(T, dtype=np.int64)
    phases[start_move:grasp_lift_idx] = 1         # REACH
    phases[grasp_lift_idx:drink_start] = 2        # FORWARD_TRANSPORT
    phases[drink_start : drink_end + 1] = 3       # DRINK
    phases[drink_end + 1 : release_idx] = 4       # BACK_TRANSPORT
    phases[release_idx : end_move + 1] = 5        # RETURN_HAND

    # Sequence-level hysteresis median smoothing to eliminate micro-jitter boundaries
    med_k = max(3, int(round(min_phase_sec * fps)))
    if med_k % 2 == 0:
        med_k += 1
    if T > med_k:
        phases = median_filter(phases, size=med_k, mode="nearest").astype(np.int64)

    collapsed_ids = collapse_phase_sequence(phases)
    collapsed_names = tuple(DRINKING_PHASE_NAMES[i] for i in collapsed_ids)

    # Compare discovered active sequence (ignoring leading/trailing IDLE) against ideal 5-phase SRRR Drinking template
    active_ids = [i for i in collapsed_ids if i != 0]
    primseq_eval = compute_primseq_metrics([1, 2, 3, 4, 5], active_ids)

    phase_durations = {
        name: round(float(np.sum(phases == idx)) * dt, 3) for idx, name in enumerate(DRINKING_PHASE_NAMES)
    }
    total_move_time = round(float(np.sum(phases > 0)) * dt, 3)

    # Kinematic smoothness & TTPV during REACH + FORWARD_TRANSPORT
    trans_mask = (phases == 1) | (phases == 2)
    spd_active = wrist_speed[start_move : end_move + 1] if end_move > start_move + 5 else wrist_speed
    spd_trans = wrist_speed[trans_mask] if np.sum(trans_mask) >= 5 else spd_active

    ttpv_idx = int(np.argmax(spd_trans))
    ttpv_ratio = ttpv_idx / max(1, len(spd_trans) - 1)

    sparc = compute_sparc(spd_active, fps=fps)
    nmu_total = compute_nmu(spd_active, fps=fps)
    nmu_trans = compute_nmu(spd_trans, fps=fps)

    # Metric Trunk Displacement (mm): convert torso-normalized displacement to mm using calibrated torso length
    # (or real metric torso_length if sequence already carried meters)
    metric_scale_mm = torso_length_mm if norm_seq.is_torso_normalized else 1000.0
    trunk_disp_mm = float(np.percentile(f["trunk_disp"], 98)) * metric_scale_mm

    # Head-drop ratio at DRINK peak
    head_drop = max(0.0, float(f["head_vertical_drop"][min_h2h_idx]))
    hand_lift = max(0.05, float(wrist_lift_y[min_h2h_idx]))
    head_drop_ratio = head_drop / (head_drop + hand_lift)

    # Inter-joint Shoulder-Elbow coordination during Reach + Forward Transport
    sh_seg = f["paretic_shoulder_elev_deg"][trans_mask] if np.sum(trans_mask) >= 6 else f["paretic_shoulder_elev_deg"]
    el_seg = f["paretic_elbow_ext_deg"][trans_mask] if np.sum(trans_mask) >= 6 else f["paretic_elbow_ext_deg"]
    if np.std(sh_seg) > 1e-4 and np.std(el_seg) > 1e-4:
        sh_el_corr = float(np.corrcoef(sh_seg, el_seg)[0, 1])
    else:
        sh_el_corr = 0.0

    sh_rom = float(np.percentile(f["paretic_shoulder_elev_deg"], 97) - np.percentile(f["paretic_shoulder_elev_deg"], 3))
    el_rom = float(np.percentile(f["paretic_elbow_ext_deg"], 97) - np.percentile(f["paretic_elbow_ext_deg"], 3))

    return SRRRDrinkingAnalysis(
        total_movement_time_sec=total_move_time,
        phase_durations_sec=phase_durations,
        primitive_sequence=collapsed_names,
        expected_sequence_edit_score=primseq_eval["edit_score"],
        peak_wrist_velocity=round(vmax, 4),
        time_to_peak_velocity_ratio=round(float(ttpv_ratio), 4),
        sparc_smoothness=round(sparc, 4),
        nmu_total=nmu_total,
        nmu_forward_transport=nmu_trans,
        trunk_displacement_mm=round(trunk_disp_mm, 1),
        peak_trunk_forward_lean_deg=round(float(np.percentile(f["trunk_forward_lean_deg"], 97)), 2),
        peak_shoulder_hike_deg=round(float(np.percentile(f["shoulder_hike_deg"], 97)), 2),
        head_drop_ratio=round(head_drop_ratio, 4),
        shoulder_elbow_coordination_r=round(sh_el_corr, 4),
        paretic_shoulder_rom_deg=round(sh_rom, 2),
        paretic_elbow_rom_deg=round(el_rom, 2),
        frame_phases=phases,
    )
