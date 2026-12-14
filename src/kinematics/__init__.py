"""Stage 1B: Canonical Upper-Body Kinematics, Signal Conditioning & Clinical Biomarkers."""
from .biomarkers import KinematicBiomarkerSummary, compute_framewise_angles, summarize_trial_biomarkers
from .canonical import CANONICAL_JOINTS, JOINT_IDX, CanonicalSkeletonSequence
from .filtering import OneEuroFilter, butterworth_zero_phase, condition_skeleton_sequence, interpolate_short_dropouts

__all__ = [
    "CANONICAL_JOINTS",
    "JOINT_IDX",
    "CanonicalSkeletonSequence",
    "OneEuroFilter",
    "interpolate_short_dropouts",
    "butterworth_zero_phase",
    "condition_skeleton_sequence",
    "compute_framewise_angles",
    "summarize_trial_biomarkers",
    "KinematicBiomarkerSummary",
]
