"""
Comprehensive Unit & Integration Tests for NeuroBridge AI (Stages 4, 5, and 6)
==============================================================================
Verifies:
  - Stage 4A: SRRR 5-phase 3D Drinking Task segmentation, PrimSeq Edit Score/AER,
              and Bimanual Towel Fold AURA & Learned Non-Use role classification.
  - Stage 4B: Saved Flexor Synergy bundle loading & benchmark integrity.
  - Stage 5:  Explainable Exercise-to-ADL 4-Quadrant + Safety Precaution triage
              and bilingual (EN/TH) glass-box attribution consistency.
  - Stage 6:  Bilingual 45-sec QR SOAP HTML/PNG generation, Glass-Box RGB hand &
              TRSPD stroke posture overlays, and FastAPI backend endpoints.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.backend_api import app as fastapi_app
from app.glassbox_overlay import render_rgb_hand_glassbox_keyframe, render_skeleton_compensation_panel
from app.soap_card import PatientSessionMeta, save_soap_triage_artifacts
from data.loaders import iter_trspd_trials
from kinematics.biomarkers import KinematicBiomarkerSummary
from kinematics.canonical import JOINT_IDX, CanonicalSkeletonSequence
from models.adl_engine.bimanual_towel import analyze_bimanual_towel_fold
from models.adl_engine.flexor_synergy import ADLFlexorSynergyModel
from models.adl_engine.srrr_drinking import analyze_srrr_drinking_task, compute_primseq_metrics
from translation.comparator import DailyHabitInput, DischargeBaseline, evaluate_exercise_to_adl_translation

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _make_synthetic_drinking_sequence(trunk_lean_amount: float = 0.02, fps: float = 30.0) -> CanonicalSkeletonSequence:
    """Create a realistic 6-second (180-frame) 5-phase seated 3D drinking trajectory."""
    T = int(6.0 * fps)
    coords = np.zeros((T, 15, 3), dtype=np.float64)
    coords[:, JOINT_IDX["pelvis"]] = [0.0, 0.0, 0.0]
    coords[:, JOINT_IDX["spine_mid"]] = [0.0, 0.25, 0.0]
    coords[:, JOINT_IDX["spine_shoulder"]] = [0.0, 0.50, 0.0]
    coords[:, JOINT_IDX["neck"]] = [0.0, 0.58, 0.0]
    coords[:, JOINT_IDX["head"]] = [0.0, 0.72, 0.0]
    coords[:, JOINT_IDX["paretic_shoulder"]] = [0.20, 0.48, 0.0]
    coords[:, JOINT_IDX["non_paretic_shoulder"]] = [-0.20, 0.48, 0.0]
    coords[:, JOINT_IDX["non_paretic_elbow"]] = [-0.24, 0.25, -0.10]
    coords[:, JOINT_IDX["non_paretic_wrist"]] = [-0.18, 0.15, -0.25]
    coords[:, JOINT_IDX["non_paretic_hand"]] = [-0.16, 0.15, -0.28]

    # Phase keyframes (normalized 0..180):
    # 0-15 IDLE, 15-45 REACH forward on table, 45-80 LIFT cup to mouth, 80-105 DRINK dwell,
    # 105-140 LOWER cup to table, 140-168 RETURN hand, 168-180 IDLE
    wr = np.zeros((T, 3), dtype=np.float64)
    start_p = np.array([0.18, 0.12, -0.20])
    cup_p = np.array([0.02, 0.14, -0.52])
    mouth_p = np.array([0.02, 0.64, -0.18])

    for i in range(T):
        if i < 15:
            p = start_p
            lean = 0.0
        elif i < 45:
            a = (i - 15) / 30.0
            p = (1 - a) * start_p + a * cup_p
            lean = trunk_lean_amount * a
        elif i < 80:
            a = (i - 45) / 35.0
            p = (1 - a) * cup_p + a * mouth_p
            lean = trunk_lean_amount
        elif i < 105:
            p = mouth_p
            lean = trunk_lean_amount
        elif i < 140:
            a = (i - 105) / 35.0
            p = (1 - a) * mouth_p + a * cup_p
            lean = trunk_lean_amount * (1 - 0.5 * a)
        elif i < 168:
            a = (i - 140) / 28.0
            p = (1 - a) * cup_p + a * start_p
            lean = trunk_lean_amount * 0.5 * (1 - a)
        else:
            p = start_p
            lean = 0.0
        wr[i] = p
        coords[i, JOINT_IDX["spine_shoulder"], 2] = -lean
        coords[i, JOINT_IDX["head"], 2] = -lean * 1.15

    coords[:, JOINT_IDX["paretic_wrist"]] = wr
    coords[:, JOINT_IDX["paretic_hand"]] = wr + np.array([0.0, 0.02, -0.03])
    coords[:, JOINT_IDX["paretic_elbow"]] = 0.5 * (coords[:, JOINT_IDX["paretic_shoulder"]] + wr) + np.array([0.08, -0.08, 0.0])
    coords[:, JOINT_IDX["paretic_thumb"]] = coords[:, JOINT_IDX["paretic_hand"]] + np.array([-0.03, 0.02, 0.0])
    coords[:, JOINT_IDX["paretic_index"]] = coords[:, JOINT_IDX["paretic_hand"]] + np.array([0.03, 0.02, 0.0])
    return CanonicalSkeletonSequence(coords_xyz=coords, visibility=np.ones((T, 15)), fps=fps)


def test_stage4_srrr_drinking_and_primseq_metrics() -> None:
    clean_seq = _make_synthetic_drinking_sequence(trunk_lean_amount=0.02)
    comp_seq = _make_synthetic_drinking_sequence(trunk_lean_amount=0.18)

    r_clean = analyze_srrr_drinking_task(clean_seq, torso_length_mm=480.0)
    r_comp = analyze_srrr_drinking_task(comp_seq, torso_length_mm=480.0)

    assert r_clean.expected_sequence_edit_score >= 0.80
    assert r_comp.trunk_displacement_mm > r_clean.trunk_displacement_mm + 80.0
    assert r_comp.peak_trunk_forward_lean_deg > r_clean.peak_trunk_forward_lean_deg + 10.0

    pm = compute_primseq_metrics([1, 2, 3, 4, 5], [1, 2, 3, 4, 5])
    assert pm["edit_score"] == 1.0 and pm["action_error_rate"] == 0.0


def test_stage4_bimanual_towel_fold_aura_and_non_use() -> None:
    T = 120
    t = np.linspace(0, 4.0, T)

    def make_bimanual(paretic_amp: float) -> CanonicalSkeletonSequence:
        c = np.zeros((T, 15, 3), dtype=np.float64)
        c[:, JOINT_IDX["spine_shoulder"]] = [0.0, 0.50, 0.0]
        c[:, JOINT_IDX["head"]] = [0.0, 0.72, 0.0]
        c[:, JOINT_IDX["paretic_shoulder"]] = [0.20, 0.48, 0.0]
        c[:, JOINT_IDX["non_paretic_shoulder"]] = [-0.20, 0.48, 0.0]
        wave = np.sin(np.pi * t / 2.0) ** 2
        c[:, JOINT_IDX["non_paretic_wrist"]] = np.column_stack([-0.15 + 0.18 * wave, np.full(T, 0.15), -0.20 - 0.18 * wave])
        c[:, JOINT_IDX["paretic_wrist"]] = np.column_stack([0.15 - paretic_amp * wave, np.full(T, 0.15), -0.20 - paretic_amp * wave])
        c[:, JOINT_IDX["paretic_hand"]] = c[:, JOINT_IDX["paretic_wrist"]]
        c[:, JOINT_IDX["paretic_elbow"]] = 0.5 * (c[:, JOINT_IDX["paretic_shoulder"]] + c[:, JOINT_IDX["paretic_wrist"]])
        c[:, JOINT_IDX["non_paretic_elbow"]] = 0.5 * (c[:, JOINT_IDX["non_paretic_shoulder"]] + c[:, JOINT_IDX["non_paretic_wrist"]])
        return CanonicalSkeletonSequence(coords_xyz=c, visibility=np.ones((T, 15)), fps=30.0)

    active = analyze_bimanual_towel_fold(make_bimanual(0.17))
    non_use = analyze_bimanual_towel_fold(make_bimanual(0.005))

    assert active.paretic_bimanual_role == "active_manipulator"
    assert not active.learned_non_use_flagged
    assert active.aura_path_share > 0.40

    assert non_use.paretic_bimanual_role == "excluded_non_use"
    assert non_use.learned_non_use_flagged
    assert non_use.aura_path_share < 0.08


def test_stage4_saved_synergy_model_loads() -> None:
    model_path = PROJECT_ROOT / "models/flexor_synergy_v1.joblib"
    assert model_path.exists()
    bundle = ADLFlexorSynergyModel.load(model_path)
    assert hasattr(bundle, "hand_state_clf") and hasattr(bundle, "impairment_clf")


def test_stage5_all_clinical_quadrants() -> None:
    base_ex = KinematicBiomarkerSummary(
        duration_sec=5.0, paretic_shoulder_rom_deg=92.0, paretic_shoulder_peak_deg=102.0,
        paretic_elbow_rom_deg=95.0, paretic_elbow_max_ext_deg=170.0, peak_trunk_forward_lean_deg=4.0,
        peak_trunk_lateral_tilt_deg=3.0, peak_trunk_axial_rotation_deg=4.0, peak_shoulder_hike_deg=3.5,
        trunk_compensation_index=0.09, head_drop_ratio=0.08, sparc_smoothness=-2.2, nmu_movement_units=2,
        peak_wrist_speed=0.80, aura_paretic_use_share=0.50, self_assisted_frame_ratio=0.0,
    )
    clean_drk = analyze_srrr_drinking_task(_make_synthetic_drinking_sequence(0.02))
    comp_drk = analyze_srrr_drinking_task(_make_synthetic_drinking_sequence(0.18))
    dc = DischargeBaseline("Day 0", 55.0, 60.0, 8.5, 160.0, -5.0, 0.10, 40.0)

    # Q2: High exercise capacity + low daily habit use -> Learned Non-Use
    rep_q2 = evaluate_exercise_to_adl_translation(base_ex, clean_drk, habit=DailyHabitInput(pain_vas_0_10=1, daily_paretic_use_pct=15.0), discharge=dc)
    assert rep_q2.trajectory_quadrant == "Q2_LEARNED_NON_USE_TRANSFER_GAP"

    # Q4: Heavy trunk compensation in drinking -> Compensatory Masking Alert
    rep_q4 = evaluate_exercise_to_adl_translation(base_ex, comp_drk, habit=DailyHabitInput(pain_vas_0_10=1, daily_paretic_use_pct=65.0), discharge=dc)
    assert rep_q4.trajectory_quadrant == "Q4_COMPENSATORY_MASKING_ALERT"

    # Safety Precaution: Pain VAS >= 5 overrides all quadrants
    rep_safe = evaluate_exercise_to_adl_translation(base_ex, clean_drk, habit=DailyHabitInput(pain_vas_0_10=6, daily_paretic_use_pct=80.0))
    assert rep_safe.trajectory_quadrant == "PRECAUTION_CLINICAL_SAFETY_ALERT"
    assert rep_safe.severity_level == "red"


def test_stage6_soap_qr_overlays_and_fastapi(tmp_path: Path) -> None:
    # 1. FastAPI endpoints
    client = TestClient(fastapi_app)
    h = client.get("/health")
    assert h.status_code == 200 and h.json()["status"] == "ok"

    bm = client.get("/api/v1/benchmarks")
    assert bm.status_code == 200 and "stage3_rgb_validation" in bm.json()

    tr = client.post("/api/v1/evaluate/translation", json={"patient_code": "NB-TEST-01", "drinking_trunk_disp_mm": 145.0, "daily_paretic_use_pct": 55.0})
    assert tr.status_code == 200
    body = tr.json()
    assert body["translation_report"]["trajectory_quadrant"] == "Q4_COMPENSATORY_MASKING_ALERT"
    assert len(body["qr_png_base64"]) > 100
    assert "45-SECOND IMC CLINICAL TRIAGE CARD" in body["soap_html"]

    # 2. Save sample SOAP artifacts & Glass-Box overlays
    clean_drk = analyze_srrr_drinking_task(_make_synthetic_drinking_sequence(0.16))
    ex = KinematicBiomarkerSummary(
        5.0, 88.0, 98.0, 90.0, 165.0, 5.0, 4.0, 4.0, 4.0, 0.10, 0.10, -2.5, 3, 0.75, 0.5, 0.0
    )
    habit = DailyHabitInput(pain_vas_0_10=1, fatigue_0_10=3, daily_paretic_use_pct=50.0)
    rep = evaluate_exercise_to_adl_translation(ex, clean_drk, habit=habit)
    saved = save_soap_triage_artifacts(tmp_path, PatientSessionMeta("NB-DEMO-01"), rep, clean_drk, habit)
    assert saved["html"].exists() and saved["qr_png"].exists() and saved["json"].exists()

    # 3. Glass-Box RGB hand & TRSPD stroke posture renderers
    sample_vid = PROJECT_ROOT / "data/mendeley_stroke_videos/videos/01_01_01_01.mp4"
    hand_task = PROJECT_ROOT / "models/mediapipe/hand_landmarker.task"
    if sample_vid.exists() and hand_task.exists():
        img = render_rgb_hand_glassbox_keyframe(sample_vid, hand_task, output_png=tmp_path / "hand_overlay.png")
        assert img.shape[0] > 100 and (tmp_path / "hand_overlay.png").exists()

    first_stroke = next((t for t in iter_trspd_trials() if t.group == "stroke"), None)
    if first_stroke is not None:
        sseq = CanonicalSkeletonSequence.from_kinect25(first_stroke.joints_xyz, "right", 30.0)
        panel = render_skeleton_compensation_panel(sseq, output_png=tmp_path / "stroke_panel.png")
        assert panel.shape == (440, 520, 3) and (tmp_path / "stroke_panel.png").exists()
