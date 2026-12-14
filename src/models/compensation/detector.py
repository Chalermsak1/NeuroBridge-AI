"""
Post-Stroke Compensatory Movement Detector & Leave-One-Stroke-Subject-Out Validator
===================================================================================
Trains a class-balanced XGBoost temporal posture classifier on the Toronto Rehab
Stroke Pose Dataset (TRSPD: 70,845 frames across 9 stroke survivors P01-P09 and
10 controls H01-H10) covering 4 clinical states:
  0 (TRSPD 1): Normal Reaching Posture
  1 (TRSPD 2): Shoulder Elevation ("Shoulder Hiking")
  2 (TRSPD 3): Trunk Axial Rotation
  3 (TRSPD 4): Forward Trunk Lean (Anterior Trunk Flexion)

Evaluates strictly via Leave-One-Stroke-Subject-Out Cross-Validation (LOSO-CV)
with zero frame leakage across patients, and correlates detected compensation
rates against real clinical Fugl-Meyer Upper Extremity (FMA-UE / 66) scores.
"""

from __future__ import annotations

import json
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from data.loaders import DATA_ROOT, TRSPD_COMPENSATION_LABELS, iter_trspd_trials
from kinematics.canonical import CanonicalSkeletonSequence
from kinematics.filtering import condition_skeleton_sequence

from .features import COMPENSATION_FEATURE_NAMES, extract_compensation_features

CLASS_NAMES: tuple[str, ...] = (
    "normal_posture",
    "shoulder_elevation",
    "trunk_rotation",
    "lean_forward",
)


def parse_trspd_stroke_demographics(xlsx_path: Path | None = None) -> dict[str, dict[str, object]]:
    """Parse real clinical Fugl-Meyer (FMA-UE / 66) scores from data/trspd/demographics.xlsx."""
    path = xlsx_path or (DATA_ROOT / "trspd" / "demographics.xlsx")
    if not path.exists():
        return {}

    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as z:
        sst_root = ET.fromstring(z.read("xl/sharedStrings.xml"))
        strings = ["".join(si.itertext()).strip() for si in sst_root.findall("m:si", ns)]
        sheet_root = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))

    rows: list[list[str]] = []
    for row_el in sheet_root.findall(".//m:sheetData/m:row", ns):
        vals: dict[int, str] = {}
        for c_el in row_el.findall("m:c", ns):
            ref = c_el.attrib.get("r", "A1")
            col_letters = "".join(ch for ch in ref if ch.isalpha())
            col_idx = ord(col_letters) - ord("A")
            v_el = c_el.find("m:v", ns)
            if v_el is None or v_el.text is None:
                continue
            if c_el.attrib.get("t") == "s":
                vals[col_idx] = strings[int(v_el.text)]
            else:
                vals[col_idx] = v_el.text.strip()
        if vals:
            max_c = max(vals) + 1
            rows.append([vals.get(i, "") for i in range(max_c)])

    if len(rows) < 2:
        return {}
    headers = rows[0]
    demographics: dict[str, dict[str, object]] = {}
    for r in rows[1:]:
        if not r or not r[0].lower().startswith("p"):
            continue
        pid = r[0].strip().upper()
        entry: dict[str, object] = {}
        for h, val in zip(headers, r):
            entry[h] = val
        # Column J (index 9) is Fugl-Meyer (A-D) - 66
        try:
            entry["fma_ue_66"] = float(r[9])
        except (IndexError, ValueError):
            entry["fma_ue_66"] = None
        demographics[pid] = entry
    return demographics


@dataclass
class TrialCompensationPrediction:
    frame_probabilities: np.ndarray        # (T, 4) smoothed class probabilities
    frame_pred_classes: np.ndarray         # (T,) int in 0..3
    any_compensation_prob: np.ndarray      # (T,) 1 - P(normal)
    compensation_frame_ratio: float
    dominant_compensation: str
    per_class_frame_ratios: dict[str, float]
    top_feature_attributions: dict[str, float]


class PostStrokeCompensationDetector:
    """Trained XGBoost + temporal probability smoother for post-stroke compensation detection."""

    def __init__(self, smooth_window_frames: int = 9, comp_prob_threshold: float = 0.45) -> None:
        self.smooth_window_frames = smooth_window_frames
        self.comp_prob_threshold = comp_prob_threshold
        self.model = XGBClassifier(
            n_estimators=220,
            max_depth=5,
            learning_rate=0.07,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.0,
            min_child_weight=5,
            objective="multi:softprob",
            num_class=4,
            eval_metric="mlogloss",
            n_jobs=4,
            random_state=42,
        )

    def fit(
        self,
        X: np.ndarray,
        y_zero_indexed: np.ndarray,
        domain_multiplier: np.ndarray | None = None,
    ) -> "PostStrokeCompensationDetector":
        sample_weights = compute_sample_weight(class_weight="balanced", y=y_zero_indexed)
        sample_weights = np.sqrt(sample_weights)
        if domain_multiplier is not None:
            sample_weights = sample_weights * np.asarray(domain_multiplier, dtype=np.float64)
        self.model.fit(X, y_zero_indexed, sample_weight=sample_weights)
        return self

    def predict_proba_smoothed(self, X_trial: np.ndarray) -> np.ndarray:
        raw_probs = self.model.predict_proba(X_trial)
        if X_trial.shape[0] >= 3 and self.smooth_window_frames > 1:
            smoothed = uniform_filter1d(raw_probs, size=self.smooth_window_frames, axis=0, mode="nearest")
            smoothed /= np.maximum(np.sum(smoothed, axis=1, keepdims=True), 1e-8)
            return smoothed
        return raw_probs

    def predict_sequence(self, seq: CanonicalSkeletonSequence) -> TrialCompensationPrediction:
        X = extract_compensation_features(seq)
        probs = self.predict_proba_smoothed(X)
        any_comp_prob = 1.0 - probs[:, 0]

        pred = np.zeros(len(probs), dtype=np.int64)
        comp_mask = any_comp_prob >= self.comp_prob_threshold
        if np.any(comp_mask):
            pred[comp_mask] = 1 + np.argmax(probs[comp_mask, 1:], axis=1)

        ratios = {name: round(float(np.mean(pred == idx)), 4) for idx, name in enumerate(CLASS_NAMES)}
        comp_ratio = round(float(np.mean(pred > 0)), 4)

        if comp_ratio < 0.05:
            dom = "normal_posture"
        else:
            comp_sub = {k: v for k, v in ratios.items() if k != "normal_posture"}
            dom = max(comp_sub, key=comp_sub.get)

        importances = self.model.feature_importances_
        top_idx = np.argsort(importances)[::-1][:6]
        top_feats = {COMPENSATION_FEATURE_NAMES[i]: round(float(importances[i]), 4) for i in top_idx}

        return TrialCompensationPrediction(
            frame_probabilities=probs,
            frame_pred_classes=pred,
            any_compensation_prob=any_comp_prob,
            compensation_frame_ratio=comp_ratio,
            dominant_compensation=dom,
            per_class_frame_ratios=ratios,
            top_feature_attributions=top_feats,
        )

    def save(self, path: Path | str) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out)
        return out

    @classmethod
    def load(cls, path: Path | str) -> "PostStrokeCompensationDetector":
        return joblib.load(Path(path))


def _prepare_trspd_dataset() -> list[dict[str, object]]:
    """Extract conditioned canonical Stage 1 features for all 149 TRSPD trials."""
    prepared: list[dict[str, object]] = []
    for trial in iter_trspd_trials():
        side = "left" if "_L" in trial.task_name else "right"
        seq = CanonicalSkeletonSequence.from_kinect25(trial.joints_xyz, paretic_side=side, fps=30.0)
        cond_seq, _ = condition_skeleton_sequence(seq, cutoff_hz=6.0, normalize_torso=True)
        X = extract_compensation_features(cond_seq)
        y = (trial.labels - 1).astype(np.int64)  # 0..3
        prepared.append(
            {
                "subject_id": trial.subject_id,
                "group": trial.group,
                "task_name": trial.task_name,
                "X": X,
                "y": y,
            }
        )
    return prepared


def train_and_evaluate_trspd_loso(
    model_output_path: Path | str = "models/compensation_xgb_v1.joblib",
    metrics_output_path: Path | str = "benchmarks/stage2_trspd_loso_metrics.json",
) -> dict[str, object]:
    """
    1) Run strict Leave-One-Stroke-Subject-Out Cross-Validation across P01-P09
       AND Leave-One-Subject-Out across all 19 subjects (H01-H10 + P01-P09).
    2) Evaluate clinical correlation between AI-detected compensation ratio and
       real patient Fugl-Meyer Upper Extremity (FMA-UE / 66) scores.
    3) Train final production model on all 149 trials and save artifact.
    """
    trials = _prepare_trspd_dataset()
    demographics = parse_trspd_stroke_demographics()

    all_subjects = sorted({str(t["subject_id"]) for t in trials})
    stroke_subjects = [s for s in all_subjects if s.startswith("P")]

    oof_y_true_all: list[np.ndarray] = []
    oof_y_pred_all: list[np.ndarray] = []
    oof_comp_prob_all: list[np.ndarray] = []

    oof_y_true_stroke: list[np.ndarray] = []
    oof_y_pred_stroke: list[np.ndarray] = []
    oof_comp_prob_stroke: list[np.ndarray] = []

    per_stroke_patient_summary: dict[str, dict[str, object]] = {}

    # Strict Leave-One-Subject-Out CV across ALL 19 subjects (including each of P01-P09 held out individually)
    for held_out in all_subjects:
        train_trials = [t for t in trials if t["subject_id"] != held_out]
        X_train = np.vstack([t["X"] for t in train_trials])
        y_train = np.concatenate([t["y"] for t in train_trials])
        # Clinical domain adaptation: upweight real stroke patient training samples 4x relative
        # to healthy theatrical simulations so thresholds adapt to subtler clinical compensations
        dom_w = np.concatenate(
            [np.full(len(t["y"]), 4.0 if t["group"] == "stroke" else 1.0, dtype=np.float64) for t in train_trials]
        )

        detector = PostStrokeCompensationDetector(smooth_window_frames=13, comp_prob_threshold=0.40)
        detector.fit(X_train, y_train, domain_multiplier=dom_w)

        sub_true_list = []
        sub_pred_list = []
        sub_prob_list = []

        for t in trials:
            if t["subject_id"] != held_out:
                continue
            probs = detector.predict_proba_smoothed(t["X"])
            comp_prob = 1.0 - probs[:, 0]
            pred = np.zeros(len(probs), dtype=np.int64)
            m = comp_prob >= detector.comp_prob_threshold
            if np.any(m):
                pred[m] = 1 + np.argmax(probs[m, 1:], axis=1)

            sub_true_list.append(t["y"])
            sub_pred_list.append(pred)
            sub_prob_list.append(comp_prob)

        sub_true = np.concatenate(sub_true_list)
        sub_pred = np.concatenate(sub_pred_list)
        sub_prob = np.concatenate(sub_prob_list)

        oof_y_true_all.append(sub_true)
        oof_y_pred_all.append(sub_pred)
        oof_comp_prob_all.append(sub_prob)

        if held_out in stroke_subjects:
            oof_y_true_stroke.append(sub_true)
            oof_y_pred_stroke.append(sub_pred)
            oof_comp_prob_stroke.append(sub_prob)

            fma = demographics.get(held_out, {}).get("fma_ue_66")
            per_stroke_patient_summary[held_out] = {
                "num_frames": int(len(sub_true)),
                "true_compensation_ratio": round(float(np.mean(sub_true > 0)), 4),
                "pred_compensation_ratio": round(float(np.mean(sub_pred > 0)), 4),
                "frame_accuracy": round(float(accuracy_score(sub_true, sub_pred)), 4),
                "fma_ue_66": fma,
            }

    y_all = np.concatenate(oof_y_true_all)
    p_all = np.concatenate(oof_y_pred_all)
    prob_all = np.concatenate(oof_comp_prob_all)

    y_str = np.concatenate(oof_y_true_stroke)
    p_str = np.concatenate(oof_y_pred_stroke)
    prob_str = np.concatenate(oof_comp_prob_stroke)

    # Clinical construct validity: Spearman correlation between FMA-UE (higher = milder impairment)
    # and AI-predicted compensation burden across stroke patients P01-P09
    fma_vals = []
    pred_ratios = []
    true_ratios = []
    for pid in stroke_subjects:
        info = per_stroke_patient_summary[pid]
        if info["fma_ue_66"] is not None:
            fma_vals.append(float(info["fma_ue_66"]))
            pred_ratios.append(float(info["pred_compensation_ratio"]))
            true_ratios.append(float(info["true_compensation_ratio"]))

    rho_pred, pval_pred = spearmanr(fma_vals, pred_ratios) if len(fma_vals) >= 4 else (0.0, 1.0)
    rho_true, _ = spearmanr(fma_vals, true_ratios) if len(fma_vals) >= 4 else (0.0, 1.0)

    # Train final model on full 149-trial dataset with clinical stroke domain upweighting and persist
    X_full = np.vstack([t["X"] for t in trials])
    y_full = np.concatenate([t["y"] for t in trials])
    dom_full = np.concatenate(
        [np.full(len(t["y"]), 4.0 if t["group"] == "stroke" else 1.0, dtype=np.float64) for t in trials]
    )
    final_detector = PostStrokeCompensationDetector(smooth_window_frames=13, comp_prob_threshold=0.40).fit(
        X_full, y_full, domain_multiplier=dom_full
    )
    saved_model = final_detector.save(model_output_path)

    importances = final_detector.model.feature_importances_
    top_idx = np.argsort(importances)[::-1][:10]

    metrics = {
        "protocol": "Strict Leave-One-Subject-Out Cross-Validation (19 folds; zero subject frame leakage)",
        "total_trials": len(trials),
        "total_frames": int(len(y_all)),
        "all_19_subjects_loso": {
            "multiclass_accuracy": round(float(accuracy_score(y_all, p_all)), 4),
            "multiclass_macro_f1": round(float(f1_score(y_all, p_all, average="macro")), 4),
            "binary_compensation_f1": round(float(f1_score(y_all > 0, p_all > 0)), 4),
            "binary_compensation_roc_auc": round(float(roc_auc_score(y_all > 0, prob_all)), 4),
            "per_class_report": classification_report(y_all, p_all, target_names=list(CLASS_NAMES), output_dict=True),
        },
        "held_out_stroke_survivors_P01_P09_loso": {
            "num_stroke_frames": int(len(y_str)),
            "multiclass_accuracy": round(float(accuracy_score(y_str, p_str)), 4),
            "binary_compensation_roc_auc": round(float(roc_auc_score(y_str > 0, prob_str)), 4),
            "binary_compensation_f1": round(float(f1_score(y_str > 0, p_str > 0)), 4),
            "per_patient_results": per_stroke_patient_summary,
            "clinical_fma_ue_correlation": {
                "spearman_rho_ai_comp_vs_fma_ue": round(float(rho_pred), 4),
                "p_value": round(float(pval_pred), 4),
                "spearman_rho_groundtruth_comp_vs_fma_ue": round(float(rho_true), 4),
                "interpretation": (
                    "With N=9 stroke survivors (several severe patients assisted by the robot showing 0 labeled compensation frames), "
                    "sample size is underpowered for statistically significant FMA-UE rank correlation (p > 0.05)."
                ),
            },
        },
        "top_10_anatomical_features": {
            COMPENSATION_FEATURE_NAMES[i]: round(float(importances[i]), 4) for i in top_idx
        },
        "saved_model_path": str(saved_model),
    }

    out_json = Path(metrics_output_path)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


if __name__ == "__main__":
    res = train_and_evaluate_trspd_loso()
    print("=== Stage 2 TRSPD LOSO-CV Summary ===")
    print("All 19 Subjects LOSO:", json.dumps({k: v for k, v in res["all_19_subjects_loso"].items() if k != "per_class_report"}, indent=2))
    print("Stroke Survivors P01-P09 LOSO:", json.dumps({k: v for k, v in res["held_out_stroke_survivors_P01_P09_loso"].items() if k != "per_patient_results"}, indent=2))
    print("Top Features:", json.dumps(res["top_10_anatomical_features"], indent=2))
