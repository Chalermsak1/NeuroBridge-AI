"""
Stage 3B: Subject-Independent Monocular RGB Distal Exercise Quality & Seated Rehab Validation
=============================================================================================
Validates NeuroBridge AI's monocular RGB distal hand/wrist/forearm pipeline AND full-body
seated kinematics across two independent real datasets:
1. All 491 RGB tabletop stroke rehabilitation exercise videos (Mendeley 2026: bottle lift,
   forearm flexion, wrist flexion/extension, finger opening/closing) via strict 10-Fold
   Leave-One-Subject-Out Cross-Validation (Subjects 01..10; zero subject leakage).
2. All 1,205 seated ('chair' & 'wheelchair') 3D rehabilitation trials in IntelliRehabDS
   via strict subject-grouped 5-Fold Cross-Validation.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from data.loaders import DATA_ROOT, iter_intellirehab_simplified
from kinematics.biomarkers import summarize_trial_biomarkers
from kinematics.canonical import CanonicalSkeletonSequence
from kinematics.filtering import condition_skeleton_sequence

PROJECT_ROOT = DATA_ROOT.parent

METADATA_COLS = {
    "filename",
    "subject_id",
    "exercise_id",
    "is_complete",
    "repetition_id",
    "valid_extraction",
    "sampled_frames",
    "detected_frames",
    "detection_rate",
}

KEY_INTERACTION_COLS = (
    "wrist_lift_rom_palms",
    "wrist_lift_rom_img",
    "hand_pitch_rom_deg",
    "hand_pitch_max_deg",
    "full_hand_pitch_rom_deg",
    "tip_minus_wrist_dy_rom_palms",
    "finger_open_rom",
    "finger_open_max",
    "pip_ext_rom_deg",
    "pip_ext_max_deg",
    "thumb_index_ap_rom",
)


def _build_design_matrix(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Build distal kinematic matrix + prescribed exercise-context interactions."""
    num_cols = [c for c in df.columns if c not in METADATA_COLS and pd.api.types.is_numeric_dtype(df[c])]
    X_base = df[num_cols].replace([np.inf, -np.inf], np.nan).astype(np.float64).copy()
    feat_names = list(num_cols)

    if "exercise_id" in df.columns:
        for ex in ("01", "02", "03", "04"):
            ind = (df["exercise_id"].astype(str).str.zfill(2) == ex).astype(np.float64)
            col_name = f"ex_{ex}"
            X_base[col_name] = ind
            feat_names.append(col_name)
            for kcol in KEY_INTERACTION_COLS:
                if kcol in X_base.columns:
                    iname = f"ex_{ex}_x_{kcol}"
                    X_base[iname] = ind * X_base[kcol].fillna(0.0)
                    feat_names.append(iname)

    return X_base.to_numpy(dtype=np.float32), feat_names


class RGBExerciseQualityValidator:
    """Calibrated ensemble (XGBoost + ExtraTrees + L2 Logistic) for subject-independent clinical validation."""

    def __init__(self) -> None:
        xgb = XGBClassifier(
            n_estimators=220,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.75,
            reg_lambda=2.0,
            min_child_weight=3,
            eval_metric="logloss",
            random_state=42,
            n_jobs=4,
        )
        et = ExtraTreesClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=4,
        )
        lr = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=42)),
            ]
        )
        self.pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "ensemble",
                    VotingClassifier(estimators=[("xgb", xgb), ("et", et), ("lr", lr)], voting="soft", weights=[2.0, 1.5, 1.0]),
                ),
            ]
        )
        self.feature_names: list[str] = []

    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: list[str]) -> "RGBExerciseQualityValidator":
        self.feature_names = list(feature_names)
        self.pipeline.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.pipeline.predict_proba(X)[:, 1]

    def save(self, path: Path | str) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out)
        return out


def evaluate_seated_intellirehabds() -> dict[str, object]:
    """Cross-validate Stage 1 biomarkers on seated ('chair' & 'wheelchair') trials in IntelliRehabDS."""
    rows: list[dict[str, object]] = []
    for trial in iter_intellirehab_simplified():
        if trial.posture not in ("chair", "wheelchair") or trial.joints_xyz.shape[0] < 10:
            continue
        seq_r, _ = condition_skeleton_sequence(CanonicalSkeletonSequence.from_kinect25(trial.joints_xyz, "right", 30.0))
        seq_l, _ = condition_skeleton_sequence(CanonicalSkeletonSequence.from_kinect25(trial.joints_xyz, "left", 30.0))
        br = summarize_trial_biomarkers(seq_r)
        bl = summarize_trial_biomarkers(seq_l)
        b = bl if bl.paretic_shoulder_rom_deg > br.paretic_shoulder_rom_deg else br
        rows.append(
            {
                "subject_id": trial.subject_id,
                "gesture_id": trial.gesture_id,
                "posture": trial.posture,
                "is_correct": int(trial.is_correct),
                **b.to_dict(),
            }
        )

    df_ir = pd.DataFrame(rows)
    num_cols = [c for c in df_ir.columns if c not in ("subject_id", "gesture_id", "posture", "is_correct")]
    X_df = df_ir[num_cols].copy()
    for g in sorted(df_ir["gesture_id"].unique()):
        X_df[f"gest_{g}"] = (df_ir["gesture_id"] == g).astype(np.float32)

    X = X_df.to_numpy(dtype=np.float32)
    y = df_ir["is_correct"].to_numpy(dtype=np.int64)
    groups = df_ir["subject_id"].to_numpy()

    gkf = GroupKFold(n_splits=min(5, len(np.unique(groups))))
    oof_prob = np.zeros(len(y), dtype=np.float64)
    for tr, te in gkf.split(X, y, groups):
        clf = RGBExerciseQualityValidator().fit(X[tr], y[tr], list(X_df.columns))
        oof_prob[te] = clf.predict_proba(X[te])

    oof_pred = (oof_prob >= 0.5).astype(np.int64)
    return {
        "seated_trials_evaluated": int(len(df_ir)),
        "unique_seated_subjects": int(len(np.unique(groups))),
        "chair_trials": int((df_ir["posture"] == "chair").sum()),
        "wheelchair_trials": int((df_ir["posture"] == "wheelchair").sum()),
        "group_kfold_accuracy": round(float(accuracy_score(y, oof_pred)), 4),
        "group_kfold_f1": round(float(f1_score(y, oof_pred)), 4),
        "group_kfold_roc_auc": round(float(roc_auc_score(y, oof_prob)), 4),
    }


def train_and_evaluate_stage3_rgb(
    features_csv: Path | str = "data/processed/mendeley_rgb_hand_features.csv",
    model_output_path: Path | str = "models/rgb_exercise_quality_v1.joblib",
    metrics_output_path: Path | str = "benchmarks/stage3_rgb_validation_metrics.json",
) -> dict[str, object]:
    df = pd.read_csv(PROJECT_ROOT / features_csv)
    valid_df = df[df["valid_extraction"] == True].reset_index(drop=True)  # noqa: E712

    X, feat_names = _build_design_matrix(valid_df)
    y = valid_df["is_complete"].to_numpy(dtype=np.int64)
    groups = valid_df["subject_id"].astype(str).str.zfill(2).to_numpy()

    # 1. Global exercise-conditioned 10-Fold Leave-One-Subject-Out Cross-Validation
    logo = LeaveOneGroupOut()
    oof_prob = np.zeros(len(y), dtype=np.float64)
    per_subject: dict[str, dict[str, object]] = {}

    for tr_idx, te_idx in logo.split(X, y, groups):
        sub_id = str(groups[te_idx[0]])
        validator = RGBExerciseQualityValidator().fit(X[tr_idx], y[tr_idx], feat_names)
        probs = validator.predict_proba(X[te_idx])
        oof_prob[te_idx] = probs
        preds = (probs >= 0.5).astype(np.int64)
        per_subject[sub_id] = {
            "num_videos": int(len(te_idx)),
            "accuracy": round(float(accuracy_score(y[te_idx], preds)), 4),
            "f1": round(float(f1_score(y[te_idx], preds, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y[te_idx], probs)), 4) if len(np.unique(y[te_idx])) > 1 else None,
        }

    oof_pred = (oof_prob >= 0.5).astype(np.int64)

    exercise_descriptions = {
        "01": "Tabletop Water-Bottle Lift",
        "02": "Tabletop Forearm Flexion Raise",
        "03": "Tabletop Wrist Flexion/Extension",
        "04": "Tabletop Finger Opening/Closing",
    }

    # 2. Per-exercise LOSO breakdown (evaluated both from global model and specialist per-exercise LOSO)
    per_exercise: dict[str, dict[str, object]] = {}
    for ex_id, sub_df in valid_df.groupby(valid_df["exercise_id"].astype(str).str.zfill(2)):
        idx = sub_df.index.to_numpy()
        # Specialist per-exercise LOSO model (cleanly avoids cross-exercise feature dilution)
        sub_X, sub_fnames = _build_design_matrix(sub_df.reset_index(drop=True))
        sub_y = sub_df["is_complete"].to_numpy(dtype=np.int64)
        sub_g = sub_df["subject_id"].astype(str).str.zfill(2).to_numpy()
        spec_prob = np.zeros(len(sub_y), dtype=np.float64)
        for tr, te in LeaveOneGroupOut().split(sub_X, sub_y, sub_g):
            m = RGBExerciseQualityValidator().fit(sub_X[tr], sub_y[tr], sub_fnames)
            spec_prob[te] = m.predict_proba(sub_X[te])
        spec_pred = (spec_prob >= 0.5).astype(np.int64)

        per_exercise[f"exercise_{ex_id}"] = {
            "description": exercise_descriptions.get(ex_id, ex_id),
            "num_videos": int(len(idx)),
            "global_loso_accuracy": round(float(accuracy_score(y[idx], oof_pred[idx])), 4),
            "global_loso_roc_auc": round(float(roc_auc_score(y[idx], oof_prob[idx])), 4),
            "specialist_loso_accuracy": round(float(accuracy_score(sub_y, spec_pred)), 4),
            "specialist_loso_f1": round(float(f1_score(sub_y, spec_pred)), 4),
            "specialist_loso_roc_auc": round(float(roc_auc_score(sub_y, spec_prob)), 4),
        }

    # Fit and save final production RGB Exercise Quality Validator
    final_model = RGBExerciseQualityValidator().fit(X, y, feat_names)
    saved_path = final_model.save(PROJECT_ROOT / model_output_path)

    xgb_est = final_model.pipeline.named_steps["ensemble"].named_estimators_["xgb"]
    imp = xgb_est.feature_importances_
    top_idx = np.argsort(imp)[::-1][:10]

    seated_irds_metrics = evaluate_seated_intellirehabds()

    report = {
        "mendeley_491_rgb_distal_hand_loso": {
            "protocol": "Strict 10-Fold Leave-One-Subject-Out Cross-Validation (Subjects 01..10; zero subject leakage)",
            "modality": "MediaPipe 21-Keypoint 3D HandLandmarker (palm-length normalized distal kinematics + SPARC/NMU)",
            "total_videos": int(len(df)),
            "valid_hand_extractions": int(len(valid_df)),
            "extraction_success_rate": round(len(valid_df) / max(1, len(df)), 4),
            "mean_frame_detection_rate": round(float(valid_df["detection_rate"].mean()), 4),
            "global_loso_accuracy": round(float(accuracy_score(y, oof_pred)), 4),
            "global_loso_f1": round(float(f1_score(y, oof_pred)), 4),
            "global_loso_roc_auc": round(float(roc_auc_score(y, oof_prob)), 4),
            "per_exercise_loso": per_exercise,
            "per_held_out_subject": per_subject,
            "top_10_predictive_distal_features": {feat_names[i]: round(float(imp[i]), 4) for i in top_idx},
        },
        "intellirehabds_seated_chair_wheelchair_validation": seated_irds_metrics,
        "saved_model_path": str(saved_path),
    }

    out_json = PROJECT_ROOT / metrics_output_path
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    rep = train_and_evaluate_stage3_rgb()
    print("=== Stage 3 RGB Distal Hand Video Validation Summary ===")
    print(json.dumps(rep["mendeley_491_rgb_distal_hand_loso"], indent=2))
    print("=== Seated Chair/Wheelchair IntelliRehabDS ===")
    print(json.dumps(rep["intellirehabds_seated_chair_wheelchair_validation"], indent=2))
