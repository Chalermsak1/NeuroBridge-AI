"""
Clinical Risk & Safety Guardrails (Tactile-Anchored Home Monitoring)
====================================================================
Addresses real-world physical therapy safety concerns:
1. Discharge Tactile Envelope Enforcement: Respects PT-set pain-free shoulder ROM
   ceiling, glenohumeral subluxation impingement risk, and patient VAS pain/fatigue.
2. Self-Assistance & External Assistance Disambiguation: Prevents strong-hand lifting
   or second-person caregiver assistance from being logged as active motor recovery.
3. Velocity-Arrest ("Spastic Catch") Screening: Flags abrupt mid-arc elbow extension
   deceleration arrests suggestive of velocity-dependent flexor spasticity (Tardieu sign).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from kinematics.biomarkers import compute_framewise_angles
from kinematics.canonical import CanonicalSkeletonSequence


@dataclass(frozen=True)
class ClinicalSafetyEnvelope:
    """Discharge hands-on physical exam bounds configured by the supervising PT/OT."""

    pain_free_shoulder_max_deg: float = 125.0
    has_shoulder_subluxation: bool = False
    modified_ashworth_spasticity: int = 0  # 0..4
    patient_reported_pain_vas: int = 0     # 0..10 pre/post session check
    patient_reported_fatigue: int = 0      # 0..10 neurogenic fatigue check


@dataclass(frozen=True)
class ClinicalSafetyReport:
    safe_to_continue: bool
    pause_session_recommended: bool
    self_assistance_detected: bool
    self_assisted_frame_ratio: float
    caregiver_in_frame_detected: bool
    spastic_catch_suspected: bool
    spastic_catch_count: int
    impingement_or_rom_exceeded: bool
    high_fatigue_adaptation_active: bool
    clinical_flags: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        d = asdict(self)
        d["clinical_flags"] = list(self.clinical_flags)
        return d


def assess_clinical_safety_risks(
    seq: CanonicalSkeletonSequence,
    envelope: ClinicalSafetyEnvelope | None = None,
    secondary_person_detected_ratio: float = 0.0,
) -> ClinicalSafetyReport:
    """Evaluate movement sequence against clinical safety and assistance guardrails."""
    env = envelope or ClinicalSafetyEnvelope()
    norm_seq = seq.normalize_to_torso_frame() if not seq.is_torso_normalized else seq
    f = compute_framewise_angles(norm_seq)

    flags: list[str] = []
    pause = False

    # 1. Patient-reported pain & post-stroke fatigue gate
    if env.patient_reported_pain_vas >= 5:
        pause = True
        flags.append(
            f"Pain alert (VAS {env.patient_reported_pain_vas}/10): Pause active loading and notify supervising PT."
        )
    high_fatigue = env.patient_reported_fatigue >= 6
    if high_fatigue:
        flags.append(
            f"High neurogenic fatigue ({env.patient_reported_fatigue}/10): Shorten check-in to gentle baseline."
        )

    # 2. Self-assistance (unaffected hand lifting paretic wrist) & caregiver-in-frame
    moving = f["paretic_wrist_disp"] > 0.15
    self_ratio = float(np.mean(f["inter_wrist_dist"][moving] < 0.24)) if np.any(moving) else 0.0
    self_assist = self_ratio >= 0.25
    if self_assist:
        flags.append(
            f"Self-assisted movement ({self_ratio * 100:.0f}% coupled frames): Logged as active-assisted ROM, not independent active recovery."
        )

    caregiver_assist = secondary_person_detected_ratio >= 0.15
    if caregiver_assist:
        flags.append(
            "Secondary person detected in workspace: Trial flagged as potentially caregiver-assisted."
        )

    # 3. Hemiplegic shoulder subluxation / pain-free ROM ceiling check
    peak_sh = float(np.percentile(f["paretic_shoulder_elev_deg"], 97))
    peak_hike = float(np.percentile(f["shoulder_hike_deg"], 97))
    sublux_limit = min(env.pain_free_shoulder_max_deg, 90.0 if env.has_shoulder_subluxation else env.pain_free_shoulder_max_deg)
    impingement_risk = (peak_sh > sublux_limit) or (env.has_shoulder_subluxation and peak_hike > 12.0)
    if impingement_risk:
        flags.append(
            f"Shoulder impingement precaution: Peak elevation ({peak_sh:.1f}°) or hike ({peak_hike:.1f}°) exceeded safe envelope ({sublux_limit:.0f}°)."
        )

    # 4. Tardieu-inspired velocity-arrest ("spastic catch") screener during elbow extension
    el = f["paretic_elbow_ext_deg"]
    el_vel = f["paretic_elbow_ang_vel"]  # positive when extending
    el_acc = f["paretic_elbow_ang_acc"]
    mid_arc_extending = (el >= 70.0) & (el <= 155.0) & (el_vel > 25.0)
    catch_count = 0
    if np.sum(mid_arc_extending) >= 5:
        iqr_acc = float(np.percentile(np.abs(el_acc), 75) - np.percentile(np.abs(el_acc), 25))
        thresh = -max(350.0, 4.0 * iqr_acc)
        # Sharp negative deceleration followed within ~150 ms by velocity drop below 15 deg/s before full extension
        win_frames = max(2, int(round(0.15 * norm_seq.fps)))
        candidates = np.where((el >= 70.0) & (el <= 150.0) & (el_acc < thresh))[0]
        last_idx = -999
        for idx in candidates:
            if idx - last_idx < win_frames:
                continue
            pre_v = float(np.max(el_vel[max(0, idx - win_frames) : idx + 1]))
            post_v = float(np.min(el_vel[idx : min(len(el_vel), idx + win_frames + 1)]))
            if pre_v > 35.0 and post_v < 10.0:
                catch_count += 1
                last_idx = idx

    spastic_catch = catch_count >= 2
    if spastic_catch:
        flags.append(
            f"Mid-arc velocity arrest ({catch_count} events): Screen for velocity-dependent flexor spasticity catch at next PT/MD review."
        )

    return ClinicalSafetyReport(
        safe_to_continue=not pause,
        pause_session_recommended=pause,
        self_assistance_detected=self_assist,
        self_assisted_frame_ratio=round(self_ratio, 4),
        caregiver_in_frame_detected=caregiver_assist,
        spastic_catch_suspected=spastic_catch,
        spastic_catch_count=catch_count,
        impingement_or_rom_exceeded=impingement_risk,
        high_fatigue_adaptation_active=high_fatigue,
        clinical_flags=tuple(flags),
    )
