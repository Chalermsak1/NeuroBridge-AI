"""
Stage 6B: NeuroBridge AI FastAPI Backend Service
================================================
Run locally:
    PYTHONPATH=.:src .venv/bin/uvicorn app.backend_api:app --reload --port 8000
"""

from __future__ import annotations

import base64
import json
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.soap_card import PatientSessionMeta, render_soap_triage_html
from kinematics.biomarkers import KinematicBiomarkerSummary
from models.adl_engine.bimanual_towel import BimanualTowelAnalysis
from models.adl_engine.srrr_drinking import SRRRDrinkingAnalysis
from models.exercise_quality.extract_rgb_features import extract_single_video_kinematics
from models.exercise_quality.train_rgb_validator import _build_design_matrix
from translation.comparator import (
    DailyHabitInput,
    DischargeBaseline,
    evaluate_exercise_to_adl_translation,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
BENCHMARKS_DIR = PROJECT_ROOT / "benchmarks"

app = FastAPI(
    title="NeuroBridge AI Clinical API",
    version="0.1.0",
    description="Calibrated Tabletop Functional Kinematics, Exercise-to-ADL Translation & 45-Second QR Clinical SOAP Service.",
)


class TranslationEvaluationRequest(BaseModel):
    patient_code: str = "NB-IMC-0042"
    affected_side: str = "right"
    weeks_post_discharge: int = 6
    lang: str = Field(default="both", pattern="^(en|th|both)$")
    # Layer 1: Exercise Capacity
    exercise_shoulder_rom_deg: float = 88.0
    exercise_elbow_rom_deg: float = 92.0
    exercise_tci: float = 0.10
    exercise_fwd_lean_deg: float = 5.0
    exercise_sh_hike_deg: float = 4.0
    exercise_sparc: float = -2.4
    # Layer 2A: SRRR 3D Drinking Task
    drinking_time_sec: float = 6.2
    drinking_trunk_disp_mm: float = 135.0
    drinking_fwd_lean_deg: float = 19.0
    drinking_sh_hike_deg: float = 14.5
    drinking_head_drop_ratio: float = 0.32
    drinking_sparc: float = -4.3
    drinking_nmu: int = 9
    drinking_shoulder_rom_deg: float = 62.0
    drinking_elbow_rom_deg: float = 64.0
    # Layer 2B: Bimanual Towel Fold
    bimanual_aura_path_share: float = 0.18
    bimanual_coupling_r: float = 0.22
    # Layer 3: Daily Habit & Safety
    pain_vas_0_10: int = 1
    fatigue_0_10: int = 3
    daily_paretic_use_pct: float = 35.0
    # Optional Discharge Baseline
    discharge_fti_score: float | None = 42.0
    discharge_trunk_disp_mm: float | None = 155.0
    discharge_drinking_time_sec: float | None = 8.4


@app.get("/health")
def health_check() -> dict[str, object]:
    return {
        "status": "ok",
        "service": "NeuroBridge AI",
        "models_available": {
            "compensation_xgb": (MODELS_DIR / "compensation_xgb_v1.joblib").exists(),
            "rgb_exercise_quality": (MODELS_DIR / "rgb_exercise_quality_v1.joblib").exists(),
            "flexor_synergy": (MODELS_DIR / "flexor_synergy_v1.joblib").exists(),
            "mediapipe_hand_task": (MODELS_DIR / "mediapipe" / "hand_landmarker.task").exists(),
            "mediapipe_pose_task": (MODELS_DIR / "mediapipe" / "pose_landmarker_full.task").exists(),
        },
    }


@app.get("/api/v1/benchmarks")
def get_verified_benchmarks() -> dict[str, object]:
    out: dict[str, object] = {}
    for key, fname in (
        ("stage2_trspd_loso", "stage2_trspd_loso_metrics.json"),
        ("stage3_rgb_validation", "stage3_rgb_validation_metrics.json"),
        ("stage4_adl_synergy", "stage4_adl_synergy_metrics.json"),
    ):
        p = BENCHMARKS_DIR / fname
        if p.exists():
            out[key] = json.loads(p.read_text(encoding="utf-8"))
    return out


@app.post("/api/v1/analyze/rgb-video")
async def analyze_rgb_video(
    file: UploadFile = File(...),
    exercise_id: str = Form("01"),
) -> dict[str, object]:
    model_path = MODELS_DIR / "rgb_exercise_quality_v1.joblib"
    if not model_path.exists():
        raise HTTPException(status_code=503, detail="Stage 3 RGB model not trained yet.")

    suffix = Path(file.filename or "clip.mp4").suffix or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
        tmp.write(await file.read())
        tmp.flush()
        feats = extract_single_video_kinematics(Path(tmp.name), target_fps=10.0, max_dim=480)

    if not feats.get("valid_extraction"):
        raise HTTPException(status_code=422, detail="Could not detect hand landmarks in uploaded video.")

    validator = joblib.load(model_path)
    row = {"exercise_id": str(exercise_id).zfill(2), **feats}
    df_one = pd.DataFrame([row])
    X_one, fnames = _build_design_matrix(df_one)
    # Align feature columns to trained model order safely
    aligned = pd.DataFrame(X_one, columns=fnames).reindex(columns=validator.feature_names, fill_value=0.0).to_numpy(dtype=np.float32)
    prob_complete = float(validator.predict_proba(aligned)[0])

    return {
        "exercise_id": str(exercise_id).zfill(2),
        "completion_probability": round(prob_complete, 4),
        "predicted_status": "complete" if prob_complete >= 0.5 else "incomplete",
        "distal_kinematics": feats,
    }


@app.post("/api/v1/evaluate/translation")
def evaluate_translation_endpoint(req: TranslationEvaluationRequest) -> dict[str, object]:
    exercise = KinematicBiomarkerSummary(
        duration_sec=5.0,
        paretic_shoulder_rom_deg=req.exercise_shoulder_rom_deg,
        paretic_shoulder_peak_deg=req.exercise_shoulder_rom_deg + 10.0,
        paretic_elbow_rom_deg=req.exercise_elbow_rom_deg,
        paretic_elbow_max_ext_deg=165.0,
        peak_trunk_forward_lean_deg=req.exercise_fwd_lean_deg,
        peak_trunk_lateral_tilt_deg=4.0,
        peak_trunk_axial_rotation_deg=5.0,
        peak_shoulder_hike_deg=req.exercise_sh_hike_deg,
        trunk_compensation_index=req.exercise_tci,
        head_drop_ratio=0.10,
        sparc_smoothness=req.exercise_sparc,
        nmu_movement_units=3,
        peak_wrist_speed=0.75,
        aura_paretic_use_share=0.50,
        self_assisted_frame_ratio=0.0,
    )
    drinking = SRRRDrinkingAnalysis(
        total_movement_time_sec=req.drinking_time_sec,
        phase_durations_sec={"REACH": 1.2, "FORWARD_TRANSPORT": 1.6, "DRINK": 1.2, "BACK_TRANSPORT": 1.3, "RETURN_HAND": 0.9},
        primitive_sequence=("IDLE", "REACH", "FORWARD_TRANSPORT", "DRINK", "BACK_TRANSPORT", "RETURN_HAND", "IDLE"),
        expected_sequence_edit_score=1.0,
        peak_wrist_velocity=0.65,
        time_to_peak_velocity_ratio=0.35,
        sparc_smoothness=req.drinking_sparc,
        nmu_total=req.drinking_nmu,
        nmu_forward_transport=max(1, req.drinking_nmu // 2),
        trunk_displacement_mm=req.drinking_trunk_disp_mm,
        peak_trunk_forward_lean_deg=req.drinking_fwd_lean_deg,
        peak_shoulder_hike_deg=req.drinking_sh_hike_deg,
        head_drop_ratio=req.drinking_head_drop_ratio,
        shoulder_elbow_coordination_r=0.45,
        paretic_shoulder_rom_deg=req.drinking_shoulder_rom_deg,
        paretic_elbow_rom_deg=req.drinking_elbow_rom_deg,
        frame_phases=np.zeros(10, dtype=np.int64),
    )

    role = (
        "active_manipulator"
        if req.bimanual_aura_path_share >= 0.30
        else ("passive_stabilizer" if req.bimanual_aura_path_share >= 0.08 else "excluded_non_use")
    )
    bimanual = BimanualTowelAnalysis(
        duration_sec=8.0,
        aura_path_share=req.bimanual_aura_path_share,
        aura_active_time_ratio=req.bimanual_aura_path_share,
        bimanual_velocity_coupling_r=req.bimanual_coupling_r,
        bimanual_symmetry_ratio=min(req.bimanual_aura_path_share, 1.0 - req.bimanual_aura_path_share) / max(1.0 - req.bimanual_aura_path_share, 1e-6),
        paretic_workspace_excursion=0.25 if req.bimanual_aura_path_share >= 0.08 else 0.04,
        non_paretic_workspace_excursion=0.55,
        paretic_bimanual_role=role,
        learned_non_use_flagged=(role == "excluded_non_use"),
        peak_trunk_compensation_deg=req.drinking_fwd_lean_deg,
    )
    habit = DailyHabitInput(
        pain_vas_0_10=req.pain_vas_0_10,
        fatigue_0_10=req.fatigue_0_10,
        daily_paretic_use_pct=req.daily_paretic_use_pct,
    )
    discharge = (
        DischargeBaseline(
            discharge_date="Baseline (Hospital Discharge)",
            exercise_shoulder_rom_deg=60.0,
            exercise_elbow_rom_deg=65.0,
            drinking_time_sec=req.discharge_drinking_time_sec or 8.4,
            drinking_trunk_disp_mm=req.discharge_trunk_disp_mm or 155.0,
            drinking_sparc=-5.1,
            bimanual_aura=0.12,
            fti_score=req.discharge_fti_score,
        )
        if req.discharge_fti_score is not None
        else None
    )

    report = evaluate_exercise_to_adl_translation(exercise, drinking, bimanual=bimanual, habit=habit, discharge=discharge)
    meta = PatientSessionMeta(
        patient_code=req.patient_code,
        affected_side=req.affected_side,
        weeks_post_discharge=req.weeks_post_discharge,
    )
    soap_html, qr_bytes, qr_payload = render_soap_triage_html(
        meta, report, drinking, habit, bimanual=bimanual, lang=req.lang
    )

    return {
        "translation_report": report.to_dict(),
        "qr_payload": qr_payload,
        "qr_png_base64": base64.b64encode(qr_bytes).decode("ascii"),
        "soap_html": soap_html,
    }
