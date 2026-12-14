"""
Stage 4A: Standardized Bimanual Towel Fold & Learned Non-Use (AURA) Analyzer
============================================================================
Quantifies bilateral upper-limb coordination and spontaneous paretic arm
engagement during the tabletop Bimanual Towel Fold ADL:
  - AURA (Affected-Arm Use Rate): paretic share of bimanual path length & active time
  - Bimanual Temporal Coupling: cross-correlation of left/right wrist speed envelopes
  - Robinson Symmetry Ratio: min(p_path, np_path) / max(p_path, np_path)
  - Clinical Role Classification:
      * active_manipulator : paretic hand actively folds/transports fabric (AURA >= 0.30)
      * passive_stabilizer : paretic hand enters workspace & pins fabric (0.08 <= AURA < 0.30)
      * excluded_non_use   : paretic hand excluded from task (AURA < 0.08 -> Learned Non-Use!)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from kinematics.biomarkers import compute_framewise_angles
from kinematics.canonical import CanonicalSkeletonSequence

EPS = 1e-8


@dataclass(frozen=True)
class BimanualTowelAnalysis:
    duration_sec: float
    aura_path_share: float
    aura_active_time_ratio: float
    bimanual_velocity_coupling_r: float
    bimanual_symmetry_ratio: float
    paretic_workspace_excursion: float
    non_paretic_workspace_excursion: float
    paretic_bimanual_role: str  # "active_manipulator" | "passive_stabilizer" | "excluded_non_use"
    learned_non_use_flagged: bool
    peak_trunk_compensation_deg: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def analyze_bimanual_towel_fold(seq: CanonicalSkeletonSequence) -> BimanualTowelAnalysis:
    """Evaluate bimanual coordination and paretic limb role on a tabletop folding sequence."""
    norm_seq = seq.normalize_to_torso_frame() if not seq.is_torso_normalized else seq
    f = compute_framewise_angles(norm_seq)
    fps = max(norm_seq.fps, 1.0)
    dt = 1.0 / fps

    p_spd = f["paretic_wrist_speed"]
    np_spd = f["non_paretic_wrist_speed"]
    p_disp = f["paretic_wrist_disp"]
    np_disp = f["non_paretic_wrist_disp"]

    p_path = float(np.sum(p_spd) * dt)
    np_path = float(np.sum(np_spd) * dt)
    aura_path = p_path / max(p_path + np_path, EPS)
    sym_ratio = min(p_path, np_path) / max(max(p_path, np_path), EPS)

    # Active movement frames for each limb (speed >= 10% of dominant limb's 95th percentile speed)
    dom_spd = max(float(np.percentile(np.maximum(p_spd, np_spd), 95)), 0.05)
    p_active = p_spd >= 0.10 * dom_spd
    np_active = np_spd >= 0.10 * dom_spd
    any_active = p_active | np_active
    aura_time = float(np.sum(p_active)) / max(int(np.sum(any_active)), 1)

    if np.std(p_spd) > 1e-5 and np.std(np_spd) > 1e-5:
        coupling_r = float(np.corrcoef(p_spd, np_spd)[0, 1])
    else:
        coupling_r = 0.0

    p_exc = float(np.percentile(p_disp, 95))
    np_exc = float(np.percentile(np_disp, 95))

    # Classify functional role of paretic limb in bimanual folding
    if aura_path >= 0.30 and p_exc >= 0.18:
        role = "active_manipulator"
        non_use = False
    elif aura_path >= 0.08 or p_exc >= 0.14:
        role = "passive_stabilizer"
        non_use = False
    else:
        role = "excluded_non_use"
        non_use = True

    return BimanualTowelAnalysis(
        duration_sec=round(norm_seq.num_frames / fps, 3),
        aura_path_share=round(aura_path, 4),
        aura_active_time_ratio=round(aura_time, 4),
        bimanual_velocity_coupling_r=round(coupling_r, 4),
        bimanual_symmetry_ratio=round(sym_ratio, 4),
        paretic_workspace_excursion=round(p_exc, 4),
        non_paretic_workspace_excursion=round(np_exc, 4),
        paretic_bimanual_role=role,
        learned_non_use_flagged=non_use,
        peak_trunk_compensation_deg=round(float(np.percentile(f["trunk_total_lean_deg"], 97)), 2),
    )
