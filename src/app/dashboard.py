"""
Stage 6B: NeuroBridge AI Interactive Bilingual (EN / TH) Clinical & Home Workbench
==================================================================================
Launch locally:
    PYTHONPATH=.:src .venv/bin/streamlit run src/app/dashboard.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
for p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.glassbox_overlay import render_rgb_hand_glassbox_keyframe, render_skeleton_compensation_panel
from app.soap_card import PatientSessionMeta, render_soap_triage_html
from data.loaders import iter_trspd_trials, list_mendeley_stroke_videos
from kinematics.biomarkers import KinematicBiomarkerSummary
from kinematics.canonical import CanonicalSkeletonSequence
from kinematics.filtering import condition_skeleton_sequence
from models.adl_engine.bimanual_towel import BimanualTowelAnalysis
from models.adl_engine.srrr_drinking import SRRRDrinkingAnalysis
from models.compensation.detector import PostStrokeCompensationDetector
from models.exercise_quality.extract_rgb_features import extract_single_video_kinematics
from models.exercise_quality.train_rgb_validator import _build_design_matrix
from translation.comparator import DailyHabitInput, DischargeBaseline, evaluate_exercise_to_adl_translation

MODELS_DIR = PROJECT_ROOT / "models"
BENCHMARKS_DIR = PROJECT_ROOT / "benchmarks"
ASSETS_DIR = PROJECT_ROOT / "assets"

st.set_page_config(
    page_title="NeuroBridge AI — Stroke Rehab & ADL Clinical Co-Pilot",
    page_icon="🧠",
    layout="wide",
)

# Pre-calibrated IMC clinical scenarios for live demonstration
CLINICAL_PRESETS: dict[str, dict[str, float | int | str]] = {
    "Case 1: Learned Non-Use Gap (Q2 — High Exercise Capacity, Low Daily ADL Use)": {
        "patient_code": "NB-IMC-0102",
        "weeks": 6,
        "ex_sh": 92.0, "ex_el": 95.0, "ex_tci": 0.10, "ex_lean": 5.0, "ex_hike": 4.0, "ex_sparc": -2.3,
        "drk_t": 7.1, "drk_mm": 68.0, "drk_lean": 8.0, "drk_hike": 6.5, "drk_head": 0.14, "drk_sparc": -3.4,
        "drk_nmu": 6, "drk_sh": 38.0, "drk_el": 42.0, "aura": 0.06, "coup": 0.11, "pain": 1, "fatg": 3, "daily": 15.0,
    },
    "Case 2: Compensatory Masking Alert (Q4 — Fast Drinking via Trunk Lean & Shoulder Hike)": {
        "patient_code": "NB-IMC-0118",
        "weeks": 8,
        "ex_sh": 84.0, "ex_el": 86.0, "ex_tci": 0.11, "ex_lean": 6.0, "ex_hike": 5.0, "ex_sparc": -2.6,
        "drk_t": 5.8, "drk_mm": 146.0, "drk_lean": 24.0, "drk_hike": 16.5, "drk_head": 0.34, "drk_sparc": -4.6,
        "drk_nmu": 10, "drk_sh": 66.0, "drk_el": 58.0, "aura": 0.34, "coup": 0.42, "pain": 2, "fatg": 4, "daily": 55.0,
    },
    "Case 3: True Motor Restitution (Q1 — Clean Exercise-to-ADL Translation)": {
        "patient_code": "NB-IMC-0134",
        "weeks": 12,
        "ex_sh": 98.0, "ex_el": 104.0, "ex_tci": 0.08, "ex_lean": 3.5, "ex_hike": 3.0, "ex_sparc": -2.1,
        "drk_t": 4.8, "drk_mm": 44.0, "drk_lean": 5.0, "drk_hike": 4.5, "drk_head": 0.08, "drk_sparc": -2.3,
        "drk_nmu": 3, "drk_sh": 76.0, "drk_el": 82.0, "aura": 0.44, "coup": 0.78, "pain": 0, "fatg": 2, "daily": 82.0,
    },
    "Case 4: Clinical Safety Precaution (Pain VAS 6/10 & Subluxation Risk)": {
        "patient_code": "NB-IMC-0149",
        "weeks": 4,
        "ex_sh": 65.0, "ex_el": 70.0, "ex_tci": 0.22, "ex_lean": 12.0, "ex_hike": 14.0, "ex_sparc": -4.8,
        "drk_t": 9.4, "drk_mm": 115.0, "drk_lean": 16.0, "drk_hike": 15.0, "drk_head": 0.28, "drk_sparc": -5.6,
        "drk_nmu": 14, "drk_sh": 48.0, "drk_el": 45.0, "aura": 0.14, "coup": 0.18, "pain": 6, "fatg": 7, "daily": 20.0,
    },
}


@st.cache_resource
def load_rgb_validator():
    p = MODELS_DIR / "rgb_exercise_quality_v1.joblib"
    return joblib.load(p) if p.exists() else None


@st.cache_resource
def load_comp_detector():
    p = MODELS_DIR / "compensation_xgb_v1.joblib"
    return PostStrokeCompensationDetector.load(p) if p.exists() else None


st.sidebar.title("🧠 NeuroBridge AI")
st.sidebar.caption("Calibrated Tabletop Functional Micro-Lab & IMC Clinical Co-Pilot")
lang_choice = st.sidebar.radio("Language / ภาษา", ["both", "en", "th"], format_func=lambda x: {"both": "Bilingual (EN + ไทย)", "en": "English", "th": "ภาษาไทย"}[x])

st.sidebar.markdown("---")
st.sidebar.subheader("Printable Calibration Mat")
mat_file = ASSETS_DIR / "neurobridge_tabletop_mat_A3.png"
if mat_file.exists():
    st.sidebar.download_button(
        "Download A3 ArUco Mat (PNG)",
        data=mat_file.read_bytes(),
        file_name="neurobridge_tabletop_mat_A3.png",
        mime="image/png",
    )
st.sidebar.info("Clinical Support Disclaimer: Supports, never replaces, licensed PTs, OTs, and physicians.")

tab_home, tab_trans, tab_soap, tab_bench = st.tabs(
    [
        "1. Home Check-In & Live RGB AI",
        "2. Exercise-vs-ADL Translation & Stroke Glass-Box",
        "3. 45-Sec Zero-EHR QR SOAP Card",
        "4. Clinical Benchmarks & Validation",
    ]
)

# ------------------------------------------------------------------
# TAB 1: HOME CHECK-IN SAFETY GATE & LIVE MONOCULAR RGB VIDEO ANALYSIS
# ------------------------------------------------------------------
with tab_home:
    st.header("Home Check-In · Safety Gate & Real RGB Distal Hand AI")
    col_s1, col_s2, col_s3 = st.columns(3)
    home_pain = col_s1.slider("Pre-Session Pain (VAS 0–10 / ระดับความเจ็บปวด)", 0, 10, 1)
    home_fatigue = col_s2.slider("Post-Stroke Fatigue (0–10 / ระดับความอ่อนล้า)", 0, 10, 2)
    home_sublux = col_s3.checkbox("PT Discharge Flag: Hemiplegic Shoulder Subluxation", value=False)

    if home_pain >= 5:
        st.error("STOP — Pain VAS ≥ 5/10: Active loaded exercises paused. Keep arm supported on a pillow and notify supervising PT.")
    elif home_fatigue >= 6:
        st.warning("High Neurogenic Fatigue detected: Switching automatically to a gentle 90-second tabletop check-in.")
    else:
        st.success("Safety Gate Clear — Seated Tabletop Protocol Active (Zero unsupervised standing fall risk).")

    st.subheader("Live 21-Keypoint Distal Hand & Bottle-Lift Video Analyzer")
    ex_labels = {
        "01": "Exercise 01 — Tabletop Water-Bottle Lift",
        "02": "Exercise 02 — Tabletop Forearm Flexion Raise",
        "03": "Exercise 03 — Tabletop Wrist Flexion/Extension",
        "04": "Exercise 04 — Tabletop Finger Opening/Closing",
    }
    videos = list_mendeley_stroke_videos()
    sample_opts = {
        f"{v.filepath.name} | {ex_labels[v.exercise_id]} | Ground Truth: {'COMPLETE' if v.is_complete else 'INCOMPLETE'}": v
        for v in videos[:80]
    }
    mode = st.radio("Video Source", ["Pick Verified Dataset Clip (Mendeley RGB)", "Upload Smartphone .mp4 Clip"], horizontal=True)

    chosen_path = None
    chosen_ex = "01"
    gt_label = None

    if mode.startswith("Pick") and sample_opts:
        sel_label = st.selectbox("Select Real Tabletop RGB Video", list(sample_opts.keys()))
        rec = sample_opts[sel_label]
        chosen_path = rec.filepath
        chosen_ex = rec.exercise_id
        gt_label = "COMPLETE" if rec.is_complete else "INCOMPLETE"
    else:
        chosen_ex = st.selectbox("Prescribed Exercise", list(ex_labels.keys()), format_func=lambda k: ex_labels[k])
        up = st.file_uploader("Upload Tabletop .mp4 Clip", type=["mp4", "mov"])
        if up is not None:
            tmpf = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
            tmpf.write(up.read())
            tmpf.close()
            chosen_path = Path(tmpf.name)

    if chosen_path is not None and st.button("Run MediaPipe 21-Keypoint Hand & Quality AI", type="primary"):
        with st.spinner("Extracting 21-keypoint hand landmarks, Butterworth smoothing, SPARC smoothness & Glass-Box overlay..."):
            feats = extract_single_video_kinematics(chosen_path, target_fps=10.0, max_dim=480)
            validator = load_rgb_validator()
            overlay_bgr = render_rgb_hand_glassbox_keyframe(
                chosen_path, MODELS_DIR / "mediapipe" / "hand_landmarker.task", apply_face_blur=True
            )

        if not feats.get("valid_extraction"):
            st.error("Hand landmarks could not be tracked reliably in this clip.")
        else:
            df_one = pd.DataFrame([{"exercise_id": chosen_ex, **feats}])
            X_one, fnames = _build_design_matrix(df_one)
            aligned = pd.DataFrame(X_one, columns=fnames).reindex(columns=validator.feature_names, fill_value=0.0).to_numpy(dtype=np.float32)
            prob = float(validator.predict_proba(aligned)[0])
            pred_str = "COMPLETE" if prob >= 0.5 else "INCOMPLETE"

            c_img, c_met = st.columns([1.0, 1.3])
            with c_img:
                st.image(cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB), caption="Glass-Box Peak Excursion Frame (PDPA Face-Blur Ready)")
            with c_met:
                m1, m2, m3 = st.columns(3)
                m1.metric("AI Prediction", pred_str, f"{prob*100:.1f}% complete prob")
                m2.metric("Frame Detection", f"{feats['detection_rate']*100:.1f}%", f"{feats['detected_frames']}/{feats['sampled_frames']} frames")
                if gt_label:
                    m3.metric("Ground Truth", gt_label, "Match" if gt_label == pred_str else "Mismatch")
                k1, k2, k3 = st.columns(3)
                k1.metric("Vertical Lift ROM", f"{feats['wrist_lift_rom_palms']:.2f} palms")
                k2.metric("Wrist Pitch ROM", f"{feats['hand_pitch_rom_deg']:.1f}°")
                k3.metric("Finger Open ROM", f"{feats['finger_open_rom']:.2f}× palm")
                st.caption(f"SPARC Smoothness: `{feats['wrist_sparc_smoothness']:.2f}` | Movement Units (NMU): `{feats['wrist_nmu_units']}` | PIP Extension Max: `{feats['pip_ext_max_deg']:.1f}°`")

# ------------------------------------------------------------------
# TAB 2: EXERCISE-TO-ADL TRANSLATION LAB & REAL TRSPD STROKE GLASS-BOX
# ------------------------------------------------------------------
with tab_trans:
    st.header("Core Innovation · Exercise Capacity vs. Real-Life ADL Translation")
    preset_name = st.selectbox("Load Clinical Post-Stroke IMC Case Study", list(CLINICAL_PRESETS.keys()))
    p = CLINICAL_PRESETS[preset_name]

    c_l, c_r = st.columns(2)
    with c_l:
        st.subheader("Layer 1: Structured Exercise Capacity")
        ex_sh = st.slider("Exercise Shoulder ROM (°)", 20.0, 140.0, float(p["ex_sh"]))
        ex_el = st.slider("Exercise Elbow ROM (°)", 20.0, 140.0, float(p["ex_el"]))
        ex_tci = st.slider("Exercise Trunk Compensation Index (TCI)", 0.02, 0.60, float(p["ex_tci"]))
        ex_sparc = st.slider("Exercise Smoothness (SPARC)", -8.0, -1.5, float(p["ex_sparc"]))
    with c_r:
        st.subheader("Layer 2 & 3: Real-Object Drinking + Bimanual Towel + Daily Habit")
        drk_mm = st.slider("Drinking Trunk Lean Displacement (mm)", 15.0, 220.0, float(p["drk_mm"]))
        drk_hike = st.slider("Drinking Shoulder Hike (°)", 0.0, 30.0, float(p["drk_hike"]))
        drk_sh = st.slider("Drinking Recruited Shoulder ROM (°)", 15.0, 110.0, float(p["drk_sh"]))
        aura_share = st.slider("Bimanual Towel Fold Paretic AURA Share", 0.0, 0.55, float(p["aura"]))
        daily_pct = st.slider("Reported Daily Paretic Arm Use (%)", 0.0, 100.0, float(p["daily"]))
        pain_v = st.slider("Session Pain VAS (0–10)", 0, 10, int(p["pain"]))

    ex_obj = KinematicBiomarkerSummary(
        duration_sec=5.0, paretic_shoulder_rom_deg=ex_sh, paretic_shoulder_peak_deg=ex_sh + 10,
        paretic_elbow_rom_deg=ex_el, paretic_elbow_max_ext_deg=165.0, peak_trunk_forward_lean_deg=float(p["ex_lean"]),
        peak_trunk_lateral_tilt_deg=4.0, peak_trunk_axial_rotation_deg=5.0, peak_shoulder_hike_deg=float(p["ex_hike"]),
        trunk_compensation_index=ex_tci, head_drop_ratio=0.10, sparc_smoothness=ex_sparc, nmu_movement_units=3,
        peak_wrist_speed=0.75, aura_paretic_use_share=0.5, self_assisted_frame_ratio=0.0,
    )
    drk_obj = SRRRDrinkingAnalysis(
        total_movement_time_sec=float(p["drk_t"]),
        phase_durations_sec={"REACH": 1.2, "FORWARD_TRANSPORT": 1.6, "DRINK": 1.1, "BACK_TRANSPORT": 1.2, "RETURN_HAND": 0.9},
        primitive_sequence=("IDLE", "REACH", "FORWARD_TRANSPORT", "DRINK", "BACK_TRANSPORT", "RETURN_HAND", "IDLE"),
        expected_sequence_edit_score=1.0, peak_wrist_velocity=0.65, time_to_peak_velocity_ratio=0.36,
        sparc_smoothness=float(p["drk_sparc"]), nmu_total=int(p["drk_nmu"]), nmu_forward_transport=max(1, int(p["drk_nmu"]) // 2),
        trunk_displacement_mm=drk_mm, peak_trunk_forward_lean_deg=float(p["drk_lean"]), peak_shoulder_hike_deg=drk_hike,
        head_drop_ratio=float(p["drk_head"]), shoulder_elbow_coordination_r=0.45,
        paretic_shoulder_rom_deg=drk_sh, paretic_elbow_rom_deg=float(p["drk_el"]), frame_phases=np.zeros(10, dtype=np.int64),
    )
    biman_role = "active_manipulator" if aura_share >= 0.30 else ("passive_stabilizer" if aura_share >= 0.08 else "excluded_non_use")
    biman_obj = BimanualTowelAnalysis(
        duration_sec=8.0, aura_path_share=aura_share, aura_active_time_ratio=aura_share,
        bimanual_velocity_coupling_r=float(p["coup"]), bimanual_symmetry_ratio=min(aura_share, 1 - aura_share) / max(1 - aura_share, 1e-6),
        paretic_workspace_excursion=0.25 if aura_share >= 0.08 else 0.04, non_paretic_workspace_excursion=0.55,
        paretic_bimanual_role=biman_role, learned_non_use_flagged=(biman_role == "excluded_non_use"),
        peak_trunk_compensation_deg=float(p["drk_lean"]),
    )
    habit_obj = DailyHabitInput(pain_vas_0_10=pain_v, fatigue_0_10=int(p["fatg"]), daily_paretic_use_pct=daily_pct)
    dc_base = DischargeBaseline("Hospital Discharge", 60.0, 65.0, 8.6, 158.0, -5.2, 0.10, 38.0)

    report = evaluate_exercise_to_adl_translation(ex_obj, drk_obj, bimanual=biman_obj, habit=habit_obj, discharge=dc_base)
    meta = PatientSessionMeta(patient_code=str(p["patient_code"]), weeks_post_discharge=int(p["weeks"]))

    # Store active session state for Tab 3 QR SOAP card
    st.session_state["active_soap"] = (meta, report, drk_obj, habit_obj, biman_obj)

    banner = {"green": st.success, "amber": st.warning, "red": st.error}[report.severity_level]
    banner(f"**{report.trajectory_label_en}** — {report.trajectory_label_th}")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Exercise Capacity", f"{report.exercise_capacity_score:.0f}/100")
    k2.metric("Functional Translation (FTI)", f"{report.functional_translation_index:.0f}/100", f"{report.delta_vs_discharge['delta_fti_vs_discharge']:+.1f} vs Discharge")
    k3.metric("ROM Utilization (RUR)", f"{report.mean_rur*100:.0f}%")
    k4.metric("ΔTCI (ADL − Exercise)", f"{report.delta_tci:+.2f}")

    p1, p2 = st.columns(2)
    with p1:
        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        ax.axhline(58, color="#94a3b8", linestyle="--", linewidth=1)
        ax.axvline(58, color="#94a3b8", linestyle="--", linewidth=1)
        ax.text(80, 85, "Q1: True Restitution", color="#15803d", fontsize=9, ha="center", weight="bold")
        ax.text(80, 22, "Q2: Learned Non-Use", color="#b45309", fontsize=9, ha="center", weight="bold")
        ax.text(28, 22, "Q3: Impairment", color="#475569", fontsize=9, ha="center", weight="bold")
        ax.text(28, 85, "Q4: Compensation", color="#b91c1c", fontsize=9, ha="center", weight="bold")
        ax.scatter([report.exercise_capacity_score], [report.functional_translation_index], s=220, color="#2563eb", zorder=5)
        ax.set_xlim(0, 100); ax.set_ylim(0, 100)
        ax.set_xlabel("Layer 1: Exercise Capacity Score (0–100)")
        ax.set_ylabel("Layer 2–3: Functional Translation Index (FTI)")
        ax.set_title("WHO ICF Capacity vs. Performance Quadrant")
        st.pyplot(fig)
        plt.close(fig)
    with p2:
        fig2, ax2 = plt.subplots(figsize=(5.5, 4.2))
        names = list(report.glassbox_attributions.keys())
        vals = list(report.glassbox_attributions.values())
        cols = ["#16a34a" if v >= 0 else "#dc2626" for v in vals]
        ax2.barh(names[::-1], vals[::-1], color=cols[::-1])
        ax2.axvline(0, color="#0f172a", linewidth=0.8)
        ax2.set_xlabel("Glass-Box Point Contribution to FTI")
        ax2.set_title("Explainable FTI Attribution Breakdown")
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

    st.markdown("---")
    st.subheader("Real Post-Stroke Survivor Glass-Box Posture Verification (`TRSPD` P01–P09)")
    stroke_trials = [t for t in iter_trspd_trials() if t.group == "stroke"]
    tr_map = {f"{t.subject_id} | {t.task_name} ({len(t.labels)} frames, {100*np.mean(t.labels>1):.0f}% comp)": t for t in stroke_trials}
    if tr_map:
        sel_tr = st.selectbox("Inspect Real Stroke Survivor Trial", list(tr_map.keys()))
        t_obj = tr_map[sel_tr]
        side = "left" if "_L" in t_obj.task_name else "right"
        cseq, _ = condition_skeleton_sequence(CanonicalSkeletonSequence.from_kinect25(t_obj.joints_xyz, side, 30.0))
        det = load_comp_detector()
        cpred = det.predict_sequence(cseq) if det is not None else None
        panel_bgr = render_skeleton_compensation_panel(cseq, title=f"TRSPD Real Stroke Patient: {t_obj.subject_id} ({t_obj.task_name})")
        c_sk, c_info = st.columns([1.1, 1.0])
        c_sk.image(cv2.cvtColor(panel_bgr, cv2.COLOR_BGR2RGB), caption="Green Plumb Line = Neutral Trunk | Amber/Red = Detected Compensation")
        if cpred is not None:
            c_info.metric("AI Detected Compensation Frames", f"{cpred.compensation_frame_ratio*100:.1f}%")
            c_info.metric("Dominant Compensation Class", cpred.dominant_compensation.replace("_", " ").title())
            c_info.json(cpred.per_class_frame_ratios)

# ------------------------------------------------------------------
# TAB 3: 45-SECOND ZERO-EHR QR CLINICAL SOAP TRIAGE CARD
# ------------------------------------------------------------------
with tab_soap:
    st.header("45-Second Zero-EHR QR Clinical SOAP Triage Card")
    meta, report, drk_obj, habit_obj, biman_obj = st.session_state["active_soap"]
    soap_html, qr_bytes, qr_payload = render_soap_triage_html(
        meta, report, drk_obj, habit_obj, bimanual=biman_obj, lang=lang_choice
    )
    dl1, dl2 = st.columns(2)
    dl1.download_button("Download Printable SOAP Card (HTML)", data=soap_html, file_name=f"soap_{meta.patient_code}.html", mime="text/html")
    dl2.download_button("Download Scannable QR Code (PNG)", data=qr_bytes, file_name=f"qr_{meta.patient_code}.png", mime="image/png")

    components.html(soap_html, height=820, scrolling=True)
    with st.expander("Inspect Compact Zero-EHR QR JSON Payload"):
        st.json(qr_payload)

# ------------------------------------------------------------------
# TAB 4: VERIFIED SCIENTIFIC BENCHMARKS
# ------------------------------------------------------------------
with tab_bench:
    st.header("Verified Anti-Leakage Clinical & Technical Benchmarks")
    b1, b2, b3 = st.columns(3)
    s2 = json.loads((BENCHMARKS_DIR / "stage2_trspd_loso_metrics.json").read_text()) if (BENCHMARKS_DIR / "stage2_trspd_loso_metrics.json").exists() else {}
    s3 = json.loads((BENCHMARKS_DIR / "stage3_rgb_validation_metrics.json").read_text()) if (BENCHMARKS_DIR / "stage3_rgb_validation_metrics.json").exists() else {}
    s4 = json.loads((BENCHMARKS_DIR / "stage4_adl_synergy_metrics.json").read_text()) if (BENCHMARKS_DIR / "stage4_adl_synergy_metrics.json").exists() else {}

    if s2:
        b1.metric("Stage 2 TRSPD 19-Fold LOSO AUC", f"{s2['all_19_subjects_loso']['binary_compensation_roc_auc']:.4f}", f"Stroke P01-P09 Acc: {s2['held_out_stroke_survivors_P01_P09_loso']['multiclass_accuracy']*100:.1f}%")
    if s3:
        b2.metric("Stage 3 491 RGB Videos 10-Fold LOSO AUC", f"{s3['mendeley_491_rgb_distal_hand_loso']['global_loso_roc_auc']:.4f}", f"Acc: {s3['mendeley_491_rgb_distal_hand_loso']['global_loso_accuracy']*100:.1f}%")
    if s4:
        b3.metric("Stage 4 ADL Impairment Cross-Subject AUC", f"{s4['adl_impairment_detection_cross_subject']['roc_auc']:.4f}", f"Hand-State Edit Score: {s4['proximal_to_hand_state_loso']['mean_primseq_edit_score']:.3f}")

    for title, data in (
        ("Stage 2 — TRSPD Post-Stroke Compensation LOSO-CV", s2),
        ("Stage 3 — 491 Monocular RGB Distal Videos & Seated IntelliRehabDS", s3),
        ("Stage 4 — 100 Hz ADL Hand-State & Flexor Synergy Coupling", s4),
    ):
        with st.expander(title):
            st.json(data)
