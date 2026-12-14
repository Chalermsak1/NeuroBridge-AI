"""
Stage 4B: Proximal-to-Distal Hand-State & Load-Induced Flexor Synergy Engine
============================================================================
Trained and validated on 100 Hz synchronized real-world ADL upper-limb & hand
kinematics (Zenodo 24460509: Drinking, Eating, Self_Grooming, Manipulation,
Shelf_reach across unimpaired S01/S02/S04 and impaired S04_imp/S08_imp):

1. Occlusion-Resilient Hand-State Predictor (IDLE / OPEN / CLOSE):
   Uses proximal shoulder/elbow angles + angular velocities + 250 ms rolling
   temporal dynamics to infer functional grasp phase even when a cup or spoon
   occludes finger keypoints in monocular video.
2. Proximal-to-Distal Flexor Synergy Quantifier:
   Quantifies how distal finger flexion (MCP/PIP) couples involuntarily with
   proximal shoulder abduction & flexion load—comparing impaired vs. unimpaired
   ADL executions and computing repetition-level impairment probability.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter, uniform_filter1d
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from data.loaders import DATA_ROOT
from kinematics.biomarkers import compute_nmu, compute_sparc
from models.adl_engine.srrr_drinking import collapse_phase_sequence, compute_primseq_metrics

PROJECT_ROOT = DATA_ROOT.parent
ADL_DIR = DATA_ROOT / "adl_kinematics"

# MCP & PIP flexion channels across Index, Middle, Ring, Pinky (from Zenodo 24460509 metadata.json)
FINGER_FLEXION_COLS: tuple[str, ...] = (
    "hand_angle_19",  # Index MCP flex
    "hand_angle_22",  # Index PIP flex
    "hand_angle_34",  # Middle MCP flex
    "hand_angle_37",  # Middle PIP flex
    "hand_angle_49",  # Ring MCP flex
    "hand_angle_52",  # Ring PIP flex
    "hand_angle_64",  # Pinky MCP flex
    "hand_angle_67",  # Pinky PIP flex
)

PROXIMAL_BASE_COLS: tuple[str, ...] = (
    "angle_1",  # Shoulder abduction/adduction (deg)
    "angle_2",  # Shoulder flexion/extension (deg)
    "angle_3",  # Shoulder internal/external rotation (deg)
    "angle_4",  # Elbow flexion/extension (deg)
    "vel_1",
    "vel_2",
    "vel_3",
    "vel_4",
)

HAND_STATE_NAMES: tuple[str, ...] = ("IDLE", "OPEN", "CLOSE")


@dataclass(frozen=True)
class SynergyCouplingSummary:
    task: str
    condition: str
    num_repetitions: int
    mean_rep_duration_sec: float
    mean_shoulder_elev_rom_deg: float
    mean_elbow_rom_deg: float
    mean_finger_flexion_at_low_load_deg: float
    mean_finger_flexion_at_high_load_deg: float
    synergy_coupling_r: float  # correlation between shoulder elevation magnitude and distal finger flexion
    mean_proximal_sparc: float
    mean_proximal_nmu: float
    open_state_fraction: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _extract_proximal_temporal_features(df_rep: pd.DataFrame, fs: float = 100.0, downsample: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """
    Downsample 100 Hz repetition to 20 Hz (matching mobile video frame rate!) and compute
    24 proximal kinematic + 250 ms rolling temporal context features per frame.
    """
    sub = df_rep.sort_values("sample_idx").iloc[::downsample].reset_index(drop=True)
    raw = sub[list(PROXIMAL_BASE_COLS)].to_numpy(dtype=np.float64)
    y = sub["label"].to_numpy(dtype=np.int64)

    eff_fs = fs / downsample
    win = max(3, int(round(0.25 * eff_fs)))  # 250 ms rolling context
    if win % 2 == 0:
        win += 1

    # Relative angles from repetition start so classifier generalizes across seating offsets
    a_rel = raw[:, :4] - np.median(raw[: min(3, len(raw)), :4], axis=0, keepdims=True)
    v = raw[:, 4:8]
    v_mag = np.linalg.norm(v, axis=1, keepdims=True)

    # Rolling mean & std of angles and velocities
    a_mean = uniform_filter1d(a_rel, size=win, axis=0, mode="nearest")
    v_mean = uniform_filter1d(v, size=win, axis=0, mode="nearest")
    a_std = np.sqrt(np.maximum(uniform_filter1d(a_rel ** 2, size=win, axis=0, mode="nearest") - a_mean ** 2, 0.0))

    # Normalized progression time in [0, 1] and instantaneous acceleration magnitude
    acc = np.gradient(v, 1.0 / eff_fs, axis=0)
    acc_mag = np.linalg.norm(acc, axis=1, keepdims=True)
    # Shoulder-to-elbow velocity ratio (synergy coupling indicator)
    sh_el_ratio = (np.abs(v[:, 0]) + np.abs(v[:, 1])) / (np.abs(v[:, 3]) + 5.0)

    X = np.hstack([a_rel, v, a_mean, v_mean, a_std, v_mag, acc_mag, sh_el_ratio[:, None]])
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32), y


def analyze_proximal_distal_synergy(df: pd.DataFrame, task: str, condition: str, fs: float = 100.0) -> SynergyCouplingSummary:
    """Quantify load-induced flexor synergy coupling across all repetitions of a given ADL task."""
    tdf = df[df["task"] == task]
    reps = sorted(tdf["repetition"].unique())

    durs, sh_roms, el_roms, low_flex, high_flex, corrs, sparcs, nmus, open_fracs = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )

    for rep_id in reps:
        rdf = tdf[tdf["repetition"] == rep_id].sort_values("sample_idx")
        if len(rdf) < 20:
            continue
        durs.append(len(rdf) / fs)
        # Combined proximal shoulder elevation load magnitude (abduction + flexion)
        a1 = rdf["angle_1"].to_numpy(dtype=np.float64)
        a2 = rdf["angle_2"].to_numpy(dtype=np.float64)
        a4 = rdf["angle_4"].to_numpy(dtype=np.float64)
        sh_load = np.hypot(a1 - a1[0], a2 - a2[0])
        sh_roms.append(float(np.percentile(sh_load, 98) - np.percentile(sh_load, 2)))
        el_roms.append(float(np.percentile(a4, 98) - np.percentile(a4, 2)))

        finger_flex = np.mean(np.abs(rdf[list(FINGER_FLEXION_COLS)].to_numpy(dtype=np.float64)), axis=1)
        p25, p75 = np.percentile(sh_load, 25), np.percentile(sh_load, 75)
        low_flex.append(float(np.mean(finger_flex[sh_load <= p25])))
        high_flex.append(float(np.mean(finger_flex[sh_load >= p75])))

        if np.std(sh_load) > 1e-4 and np.std(finger_flex) > 1e-4:
            corrs.append(float(np.corrcoef(sh_load, finger_flex)[0, 1]))
        else:
            corrs.append(0.0)

        # Downsampled 20 Hz proximal angular speed profile for SPARC & NMU smoothness
        v_mat = rdf[["vel_1", "vel_2", "vel_3", "vel_4"]].to_numpy(dtype=np.float64)[::5]
        spd = np.linalg.norm(v_mat, axis=1)
        sparcs.append(compute_sparc(spd, fps=20.0, fc=8.0))
        nmus.append(compute_nmu(spd, fps=20.0))
        open_fracs.append(float(np.mean(rdf["label"].to_numpy() == 1)))

    return SynergyCouplingSummary(
        task=task,
        condition=condition,
        num_repetitions=len(durs),
        mean_rep_duration_sec=round(float(np.mean(durs)), 3) if durs else 0.0,
        mean_shoulder_elev_rom_deg=round(float(np.mean(sh_roms)), 2) if sh_roms else 0.0,
        mean_elbow_rom_deg=round(float(np.mean(el_roms)), 2) if el_roms else 0.0,
        mean_finger_flexion_at_low_load_deg=round(float(np.mean(low_flex)), 2) if low_flex else 0.0,
        mean_finger_flexion_at_high_load_deg=round(float(np.mean(high_flex)), 2) if high_flex else 0.0,
        synergy_coupling_r=round(float(np.mean(corrs)), 4) if corrs else 0.0,
        mean_proximal_sparc=round(float(np.mean(sparcs)), 4) if sparcs else 0.0,
        mean_proximal_nmu=round(float(np.mean(nmus)), 2) if nmus else 0.0,
        open_state_fraction=round(float(np.mean(open_fracs)), 4) if open_fracs else 0.0,
    )


def _extract_repetition_impairment_vector(rdf: pd.DataFrame, fs: float = 100.0) -> np.ndarray:
    """Repetition-level proximal + synergy feature vector for impaired vs. unimpaired ADL detection."""
    sub = rdf.sort_values("sample_idx")
    a = sub[["angle_1", "angle_2", "angle_3", "angle_4"]].to_numpy(dtype=np.float64)
    v = sub[["vel_1", "vel_2", "vel_3", "vel_4"]].to_numpy(dtype=np.float64)
    a_rel = a - a[0:1]

    spd_20 = np.linalg.norm(v[::5], axis=1)
    sparc = compute_sparc(spd_20, fps=20.0, fc=8.0)
    nmu = float(compute_nmu(spd_20, fps=20.0))
    dur = len(sub) / fs

    # Shoulder-elbow interjoint correlation & velocity symmetry
    sh_el_r = float(np.corrcoef(a_rel[:, 1], a_rel[:, 3])[0, 1]) if np.std(a_rel[:, 1]) > 1e-4 and np.std(a_rel[:, 3]) > 1e-4 else 0.0
    ab_el_r = float(np.corrcoef(a_rel[:, 0], a_rel[:, 3])[0, 1]) if np.std(a_rel[:, 0]) > 1e-4 and np.std(a_rel[:, 3]) > 1e-4 else 0.0
    ttpv = float(np.argmax(spd_20)) / max(1, len(spd_20) - 1)

    roms = [float(np.percentile(a_rel[:, k], 98) - np.percentile(a_rel[:, k], 2)) for k in range(4)]
    p_vels = [float(np.percentile(np.abs(v[:, k]), 98)) for k in range(4)]
    m_vels = [float(np.mean(np.abs(v[:, k]))) for k in range(4)]
    return np.array([dur, sparc, nmu, ttpv, sh_el_r, ab_el_r, *roms, *p_vels, *m_vels], dtype=np.float32)


class ADLFlexorSynergyModel:
    """Trained bundle combining occlusion-resilient Hand-State predictor + ADL Synergy Impairment classifier."""

    def __init__(self, smooth_window: int = 7) -> None:
        self.smooth_window = smooth_window
        self.hand_state_clf = XGBClassifier(
            n_estimators=220,
            max_depth=5,
            learning_rate=0.07,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.0,
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
            n_jobs=4,
            random_state=42,
        )
        self.impairment_clf = XGBClassifier(
            n_estimators=160,
            max_depth=4,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.5,
            eval_metric="logloss",
            n_jobs=4,
            random_state=42,
        )

    def fit_hand_state(self, X: np.ndarray, y: np.ndarray) -> "ADLFlexorSynergyModel":
        sw = np.sqrt(compute_sample_weight("balanced", y))
        self.hand_state_clf.fit(X, y, sample_weight=sw)
        return self

    def predict_hand_state_sequence(self, X_rep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        probs = self.hand_state_clf.predict_proba(X_rep)
        if len(probs) >= self.smooth_window:
            probs = uniform_filter1d(probs, size=self.smooth_window, axis=0, mode="nearest")
            pred = median_filter(np.argmax(probs, axis=1), size=self.smooth_window, mode="nearest").astype(np.int64)
        else:
            pred = np.argmax(probs, axis=1).astype(np.int64)
        return pred, probs

    def fit_impairment(self, X_reps: np.ndarray, y_imp: np.ndarray) -> "ADLFlexorSynergyModel":
        sw = compute_sample_weight("balanced", y_imp)
        self.impairment_clf.fit(X_reps, y_imp, sample_weight=sw)
        return self

    def save(self, path: Path | str) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out)
        return out

    @classmethod
    def load(cls, path: Path | str) -> "ADLFlexorSynergyModel":
        return joblib.load(Path(path))


def train_and_evaluate_stage4_adl_synergy(
    model_output_path: Path | str = "models/flexor_synergy_v1.joblib",
    metrics_output_path: Path | str = "benchmarks/stage4_adl_synergy_metrics.json",
) -> dict[str, object]:
    """
    1) Load unimpaired (S01, S02, S04) & impaired (S04_imp, S08_imp) 100 Hz ADL CSVs.
    2) Benchmark cross-subject Proximal->Hand-State (IDLE/OPEN/CLOSE) inference
       using both frame macro-F1 AND NYU PrimSeq sequence Edit Score / AER!
    3) Quantify paired S04 unimpaired vs. S04_imp impaired flexor synergy coupling
       on Drinking, Self_Grooming, and Manipulation.
    4) Benchmark cross-subject impaired vs. unimpaired ADL repetition detection.
    """
    use_cols = ["subject", "task", "repetition", "sample_idx", *PROXIMAL_BASE_COLS, *FINGER_FLEXION_COLS, "label"]
    csv_files = sorted(ADL_DIR.glob("S*.csv"))
    dfs: dict[str, pd.DataFrame] = {}
    for p in csv_files:
        dfs[p.stem] = pd.read_csv(p, usecols=use_cols)

    # 1. Paired S04 unimpaired vs. S04_imp impaired flexor synergy analysis on shared ADL tasks
    paired_synergy: dict[str, dict[str, object]] = {}
    if "S04" in dfs and "S04_imp" in dfs:
        for task in ("Drinking", "Self_Grooming", "Manipulation"):
            u = analyze_proximal_distal_synergy(dfs["S04"], task, "unimpaired")
            imp = analyze_proximal_distal_synergy(dfs["S04_imp"], task, "impaired")
            paired_synergy[task] = {
                "unimpaired_S04": u.to_dict(),
                "impaired_S04_imp": imp.to_dict(),
                "delta_duration_sec": round(imp.mean_rep_duration_sec - u.mean_rep_duration_sec, 3),
                "delta_sparc_smoothness": round(imp.mean_proximal_sparc - u.mean_proximal_sparc, 4),
                "delta_nmu_units": round(imp.mean_proximal_nmu - u.mean_proximal_nmu, 2),
                "delta_shoulder_rom_deg": round(imp.mean_shoulder_elev_rom_deg - u.mean_shoulder_elev_rom_deg, 2),
            }

    # 2. Build 20 Hz proximal sequences for Hand-State classification (Leave-One-Subject-Out across S01, S02, S04 + test on impaired S08_imp!)
    rep_records: list[dict[str, object]] = []
    for name, df in dfs.items():
        base_subject = name.replace("_imp", "")
        is_imp = int(name.endswith("_imp"))
        for (task, rep_id), rdf in df.groupby(["task", "repetition"]):
            if len(rdf) < 25:
                continue
            X_seq, y_seq = _extract_proximal_temporal_features(rdf, fs=100.0, downsample=5)
            rep_vec = _extract_repetition_impairment_vector(rdf, fs=100.0)
            rep_records.append(
                {
                    "file": name,
                    "base_subject": base_subject,
                    "is_impaired": is_imp,
                    "task": str(task),
                    "rep_id": int(rep_id),
                    "X_seq": X_seq,
                    "y_seq": y_seq,
                    "rep_vec": rep_vec,
                }
            )

    # Strict Subject-Independent LOSO for Hand-State prediction (hold out entire person including both normal & _imp!)
    unique_people = sorted({str(r["base_subject"]) for r in rep_records})
    oof_hs_true, oof_hs_pred = [], []
    edit_scores, aers = [], []

    for held_person in unique_people:
        tr = [r for r in rep_records if r["base_subject"] != held_person]
        te = [r for r in rep_records if r["base_subject"] == held_person]
        if not tr or not te:
            continue
        X_tr = np.vstack([r["X_seq"] for r in tr])
        y_tr = np.concatenate([r["y_seq"] for r in tr])
        model = ADLFlexorSynergyModel(smooth_window=7).fit_hand_state(X_tr, y_tr)

        for r in te:
            pred, _ = model.predict_hand_state_sequence(r["X_seq"])
            oof_hs_true.append(r["y_seq"])
            oof_hs_pred.append(pred)
            pm = compute_primseq_metrics(collapse_phase_sequence(r["y_seq"]), collapse_phase_sequence(pred))
            edit_scores.append(pm["edit_score"])
            aers.append(pm["action_error_rate"])

    y_hs_all = np.concatenate(oof_hs_true)
    p_hs_all = np.concatenate(oof_hs_pred)

    # 3. Repetition-level Impaired vs. Unimpaired ADL Detection on the 3 shared tasks (Drinking, Self_Grooming, Manipulation)
    # Evaluated strictly via Leave-One-File-Out across S01, S02, S04, S04_imp, S08_imp (never same subject-condition in train & test)
    shared_reps = [r for r in rep_records if r["task"] in ("Drinking", "Self_Grooming", "Manipulation")]
    X_imp_all = np.vstack([r["rep_vec"] for r in shared_reps])
    y_imp_all = np.array([int(r["is_impaired"]) for r in shared_reps], dtype=np.int64)
    file_groups = np.array([str(r["file"]) for r in shared_reps])
    sub_groups = np.array([str(r["base_subject"]) for r in shared_reps])

    # Hold out each person (S01, S02, S04, S08) where training still has both classes
    oof_imp_prob = np.full(len(shared_reps), np.nan, dtype=np.float64)
    for held_file in sorted(set(file_groups)):
        te_m = file_groups == held_file
        # Also exclude same person's other file so S04 and S04_imp never leak!
        held_person = held_file.replace("_imp", "")
        tr_m = sub_groups != held_person
        if len(np.unique(y_imp_all[tr_m])) < 2:
            continue
        m_imp = ADLFlexorSynergyModel().fit_impairment(X_imp_all[tr_m], y_imp_all[tr_m])
        oof_imp_prob[te_m] = m_imp.impairment_clf.predict_proba(X_imp_all[te_m])[:, 1]

    eval_m = np.isfinite(oof_imp_prob)
    oof_imp_pred = (oof_imp_prob[eval_m] >= 0.5).astype(np.int64)

    # Train final production Stage 4 bundle on all loaded ADL repetitions and persist
    final_bundle = ADLFlexorSynergyModel(smooth_window=7)
    final_bundle.fit_hand_state(np.vstack([r["X_seq"] for r in rep_records]), np.concatenate([r["y_seq"] for r in rep_records]))
    final_bundle.fit_impairment(X_imp_all, y_imp_all)
    saved_path = final_bundle.save(PROJECT_ROOT / model_output_path)

    metrics = {
        "dataset": "Zenodo 24460509 Synchronized 100 Hz Upper-Limb & Hand ADL Kinematics",
        "files_loaded": sorted(dfs.keys()),
        "total_repetitions_processed": len(rep_records),
        "proximal_to_hand_state_loso": {
            "protocol": "Strict Leave-One-Person-Out CV (downsampled to 20 Hz mobile camera rate)",
            "classes": list(HAND_STATE_NAMES),
            "frame_accuracy": round(float(accuracy_score(y_hs_all, p_hs_all)), 4),
            "frame_macro_f1": round(float(f1_score(y_hs_all, p_hs_all, average="macro")), 4),
            "mean_primseq_edit_score": round(float(np.mean(edit_scores)), 4),
            "mean_primseq_action_error_rate": round(float(np.mean(aers)), 4),
        },
        "adl_impairment_detection_cross_subject": {
            "protocol": "Strict person-disjoint CV across Drinking, Self_Grooming, Manipulation",
            "evaluated_repetitions": int(np.sum(eval_m)),
            "accuracy": round(float(accuracy_score(y_imp_all[eval_m], oof_imp_pred)), 4),
            "f1": round(float(f1_score(y_imp_all[eval_m], oof_imp_pred)), 4),
            "roc_auc": round(float(roc_auc_score(y_imp_all[eval_m], oof_imp_prob[eval_m])), 4),
        },
        "paired_within_subject_synergy_S04_vs_S04_imp": paired_synergy,
        "saved_model_path": str(saved_path),
    }

    out_json = PROJECT_ROOT / metrics_output_path
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


if __name__ == "__main__":
    res = train_and_evaluate_stage4_adl_synergy()
    print(json.dumps(res, indent=2))
