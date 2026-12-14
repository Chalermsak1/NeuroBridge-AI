"""Stage 3: End-to-End Monocular RGB Video Extraction & Subject-Independent Quality Validation."""
from .extract_rgb_features import extract_all_mendeley_rgb_features, extract_single_video_kinematics
from .train_rgb_validator import RGBExerciseQualityValidator, train_and_evaluate_stage3_rgb

__all__ = [
    "extract_single_video_kinematics",
    "extract_all_mendeley_rgb_features",
    "RGBExerciseQualityValidator",
    "train_and_evaluate_stage3_rgb",
]
