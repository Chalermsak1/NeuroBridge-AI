"""
Stage 5: Explainable Exercise-to-ADL Functional Translation Engine
==================================================================
Core Scientific Innovation of NeuroBridge AI:
Compares Layer 1 (Unloaded Structured Rehab Exercises) vs. Layer 2 (Calibrated
SRRR 3D Drinking Task + Bimanual Towel Fold) + Layer 3 (Daily Habit Log) against
the patient's Hospital Discharge Baseline to distinguish:
  - Q1: TRUE_MOTOR_RESTITUTION        (High Capacity + Clean ADL Transfer)
  - Q2: LEARNED_NON_USE_TRANSFER_GAP  (High Capacity + Low Real-World ADL Use)
  - Q3: MOTOR_IMPAIRMENT_BOTTLENECK   (Low Capacity + Low ADL Performance)
  - Q4: COMPENSATORY_MASKING_ALERT    (Task Completed via Maladaptive Trunk/Shoulder Compensation)
  - PRECAUTION: CLINICAL_SAFETY_ALERT (Pain >= 5, Subluxation Impingement, or Spastic Catch)

Outputs exact glass-box additive attributions plus bilingual (EN / TH) clinician
& caregiver recommendations tailored for Thailand's 6-month Stroke IMC workflow.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from kinematics.biomarkers import KinematicBiomarkerSummary
from models.adl_engine.bimanual_towel import BimanualTowelAnalysis
from models.adl_engine.srrr_drinking import SRRRDrinkingAnalysis
from models.compensation.safety import ClinicalSafetyReport


@dataclass(frozen=True)
class DailyHabitInput:
    """Layer 3 brief 3-tap ecological habit & symptom check."""

    pain_vas_0_10: int = 0
    fatigue_0_10: int = 0
    daily_paretic_use_pct: float = 50.0  # 0..100 self/caregiver-reported habitual use outside test
    daily_tasks_attempted: tuple[str, ...] = ("drinking",)


@dataclass(frozen=True)
class DischargeBaseline:
    """3-minute Hospital Discharge baseline recorded alongside supervising PT/OT."""

    discharge_date: str
    exercise_shoulder_rom_deg: float
    exercise_elbow_rom_deg: float
    drinking_time_sec: float
    drinking_trunk_disp_mm: float
    drinking_sparc: float
    bimanual_aura: float
    fti_score: float


@dataclass(frozen=True)
class FunctionalTranslationReport:
    # Core Quantitative Indices
    exercise_capacity_score: float       # 0..100 (Layer 1)
    adl_functional_quality_score: float  # 0..100 (Layer 2)
    functional_translation_index: float  # 0..100 composite FTI
    shoulder_rur: float                  # ROM Utilization Ratio (shoulder)
    elbow_rur: float                     # ROM Utilization Ratio (elbow)
    mean_rur: float
    aura_composite: float                # 0..1 combined bimanual + daily habit engagement
    delta_tci: float                     # ADL TCI - Exercise TCI
    delta_trunk_lean_deg: float
    delta_shoulder_hike_deg: float
    delta_sparc_smoothness: float
    drinking_trunk_disp_mm: float
    drinking_head_drop_ratio: float
    # Clinical Quadrant & Glass-Box Explainability
    trajectory_quadrant: str
    trajectory_label_en: str
    trajectory_label_th: str
    severity_level: str                  # "green" | "amber" | "red"
    glassbox_attributions: dict[str, float]
    clinical_explanation_en: tuple[str, ...]
    clinical_explanation_th: tuple[str, ...]
    clinician_action_en: str
    clinician_action_th: str
    caregiver_nudge_en: str
    caregiver_nudge_th: str
    delta_vs_discharge: dict[str, float]

    def to_dict(self) -> dict[str, object]:
        d = asdict(self)
        d["clinical_explanation_en"] = list(self.clinical_explanation_en)
        d["clinical_explanation_th"] = list(self.clinical_explanation_th)
        return d


def evaluate_exercise_to_adl_translation(
    exercise: KinematicBiomarkerSummary,
    drinking: SRRRDrinkingAnalysis,
    bimanual: BimanualTowelAnalysis | None = None,
    habit: DailyHabitInput | None = None,
    safety: ClinicalSafetyReport | None = None,
    discharge: DischargeBaseline | None = None,
    rgb_distal_quality_prob: float | None = None,
) -> FunctionalTranslationReport:
    """
    Execute Stage 5 matched Exercise-vs-ADL comparison with exact glass-box additive
    attributions and clinical quadrant triage.
    """
    hab = habit or DailyHabitInput()

    # 1. Layer 1: Exercise Motor Capacity Score (0..100)
    sh_cap = min(1.0, exercise.paretic_shoulder_rom_deg / 95.0)
    el_cap = min(1.0, exercise.paretic_elbow_rom_deg / 95.0)
    # SPARC for healthy smooth reach sits around -1.5 to -2.5; jerky stroke is -5 to -10
    ex_smooth_norm = float(np.clip((exercise.sparc_smoothness + 7.5) / 5.5, 0.0, 1.0))
    ex_comp_pen = min(0.45, max(0.0, (exercise.trunk_compensation_index - 0.12) * 1.1))
    distal_bonus = float(rgb_distal_quality_prob) if rgb_distal_quality_prob is not None else 0.5 * (sh_cap + el_cap)

    capacity_score = float(
        np.clip(100.0 * (0.30 * sh_cap + 0.30 * el_cap + 0.20 * ex_smooth_norm + 0.20 * distal_bonus - ex_comp_pen), 0.0, 100.0)
    )

    # 2. Matched ROM Utilization Ratios (ADL recruited ROM / proven Exercise ROM, capped relative to task demand)
    # SRRR drinking requires ~65-80 deg shoulder elevation & ~70-85 deg elbow flexion-extension
    sh_demand = min(max(exercise.paretic_shoulder_rom_deg, 20.0), 80.0)
    el_demand = min(max(exercise.paretic_elbow_rom_deg, 20.0), 85.0)
    shoulder_rur = float(np.clip(drinking.paretic_shoulder_rom_deg / sh_demand, 0.0, 1.25))
    elbow_rur = float(np.clip(drinking.paretic_elbow_rom_deg / el_demand, 0.0, 1.25))
    mean_rur = float(np.clip(0.5 * (min(shoulder_rur, 1.0) + min(elbow_rur, 1.0)), 0.0, 1.0))

    # 3. Compensation Amplification Deltas (Loaded Real Cup vs. Unloaded Exercise)
    # Convert drinking trunk displacement (mm) to approximate TCI relative to 300 mm standardized SRRR reach
    adl_tci = drinking.trunk_displacement_mm / 300.0
    delta_tci = adl_tci - exercise.trunk_compensation_index
    delta_trunk_lean = drinking.peak_trunk_forward_lean_deg - exercise.peak_trunk_forward_lean_deg
    delta_sh_hike = drinking.peak_shoulder_hike_deg - exercise.peak_shoulder_hike_deg
    delta_sparc = drinking.sparc_smoothness - exercise.sparc_smoothness

    # 4. Composite Spontaneous Engagement (AURA: Bimanual Towel Fold + Layer 3 Daily Habit)
    habit_share = float(np.clip(hab.daily_paretic_use_pct / 100.0, 0.0, 1.0))
    if bimanual is not None:
        # Healthy bimanual path share is ~0.50 -> normalize 0.50 to 1.0 full engagement
        biman_norm = float(np.clip(bimanual.aura_path_share / 0.45, 0.0, 1.0))
        aura_comp = 0.65 * biman_norm + 0.35 * habit_share
    else:
        aura_comp = habit_share

    # 5. Glass-Box Additive Functional Translation Index (FTI in 0..100)
    adl_smooth_norm = float(np.clip((drinking.sparc_smoothness + 7.5) / 5.5, 0.0, 1.0))
    c_rur = round(38.0 * mean_rur, 2)
    c_aura = round(34.0 * aura_comp, 2)
    c_smooth = round(28.0 * adl_smooth_norm, 2)

    pen_trunk = -round(min(30.0, max(0.0, (drinking.trunk_displacement_mm - 55.0) * 0.25)), 2)
    pen_delta_tci = -round(min(18.0, max(0.0, delta_tci * 45.0)), 2)
    pen_hike = -round(min(14.0, max(0.0, (drinking.peak_shoulder_hike_deg - 8.0) * 1.0)), 2)
    pen_head = -round(min(14.0, max(0.0, (drinking.head_drop_ratio - 0.18) * 45.0)), 2)

    adl_quality = float(np.clip(c_rur + c_smooth + 24.0 * drinking.expected_sequence_edit_score + pen_trunk + pen_hike + pen_head, 0.0, 100.0))
    fti_raw = c_rur + c_aura + c_smooth + pen_trunk + pen_delta_tci + pen_hike + pen_head
    fti = float(np.clip(fti_raw, 0.0, 100.0))

    attributions = {
        "rom_utilization_transfer (+38 max)": c_rur,
        "daily_and_bimanual_use_AURA (+34 max)": c_aura,
        "adl_movement_smoothness_SPARC (+28 max)": c_smooth,
        "trunk_displacement_penalty": pen_trunk,
        "load_compensation_amplification_delta_TCI": pen_delta_tci,
        "shoulder_hiking_penalty": pen_hike,
        "head_drop_to_cup_penalty": pen_head,
    }

    # 6. Longitudinal Delta vs. Hospital Discharge Baseline
    deltas_dc: dict[str, float] = {}
    if discharge is not None:
        deltas_dc = {
            "delta_fti_vs_discharge": round(fti - discharge.fti_score, 1),
            "delta_drinking_time_sec": round(drinking.total_movement_time_sec - discharge.drinking_time_sec, 2),
            "delta_trunk_disp_mm": round(drinking.trunk_displacement_mm - discharge.drinking_trunk_disp_mm, 1),
            "delta_sparc": round(drinking.sparc_smoothness - discharge.drinking_sparc, 3),
            "delta_bimanual_aura": round((bimanual.aura_path_share if bimanual else habit_share * 0.5) - discharge.bimanual_aura, 3),
        }

    # 7. 4-Quadrant + Safety Precaution Triage Logic & Glass-Box Explanations
    explanations_en: list[str] = []
    explanations_th: list[str] = []

    safety_alert = (
        hab.pain_vas_0_10 >= 5
        or (safety is not None and (safety.pause_session_recommended or safety.spastic_catch_suspected or safety.impingement_or_rom_exceeded))
    )
    heavy_compensation = (
        drinking.trunk_displacement_mm >= 95.0
        or delta_tci >= 0.16
        or drinking.peak_shoulder_hike_deg >= 13.0
        or drinking.head_drop_ratio >= 0.30
    )
    low_transfer_non_use = (
        (bimanual is not None and (bimanual.learned_non_use_flagged or bimanual.aura_path_share < 0.22))
        or mean_rur < 0.55
        or hab.daily_paretic_use_pct < 30.0
    )

    if safety_alert:
        quad = "PRECAUTION_CLINICAL_SAFETY_ALERT"
        lbl_en = "Clinical Precaution Alert (Pain / Tone / Impingement)"
        lbl_th = "แจ้งเตือนความปลอดภัยทางคลินิก (ปวด / เกร็ง / เสี่ยงข้อไหล่บาดเจ็บ)"
        sev = "red"
        explanations_en.append(f"Safety guardrail triggered (Pain VAS {hab.pain_vas_0_10}/10 or clinical safety flag active).")
        explanations_th.append(f"พบสัญญาณเตือนความปลอดภัย (ระดับความเจ็บปวด {hab.pain_vas_0_10}/10 หรือเกณฑ์ข้อควรระวังข้อไหล่/อาการเกร็ง)")
        pt_en = "Pause progressive loaded ADLs; evaluate hemiplegic shoulder pain, glenohumeral alignment, or velocity-dependent spasticity at next review."
        pt_th = "ชะลอการฝึกยกวัตถุที่มีน้ำหนัก ควรประเมินอาการปวดข้อไหล่ ภาวะข้อไหล่เคลื่อน หรือภาวะกล้ามเนื้อเกร็งในการตรวจติดตาม"
        cg_en = "Do not force arm lifting today. Keep the arm gently supported on a table pillow and notify your therapist."
        cg_th = "งดฝืนยกแขนในวันนี้ วางประคองแขนบนหมอนหรือโต๊ะอย่างสบาย และแจ้งนักกายภาพบำบัดหรือแพทย์"
    elif heavy_compensation:
        quad = "Q4_COMPENSATORY_MASKING_ALERT"
        lbl_en = "Quadrant 4: Compensatory Masking Alert (Maladaptive Trunk/Shoulder Strategy)"
        lbl_th = "กลุ่มที่ 4: เฝ้าระวังการชดเชยท่าทางผิดปกติ (Compensatory Masking)"
        sev = "amber"
        explanations_en.append(
            f"Drinking task completed in {drinking.total_movement_time_sec:.1f}s, but trunk leaned {drinking.trunk_displacement_mm:.0f} mm "
            f"(ΔTCI={delta_tci:+.2f}) with {drinking.peak_shoulder_hike_deg:.1f}° shoulder hike and {drinking.head_drop_ratio*100:.0f}% head-drop."
        )
        explanations_th.append(
            f"ยกแก้วสำเร็จใน {drinking.total_movement_time_sec:.1f} วินาที แต่มีการโน้มลำตัวชดเชย {drinking.trunk_displacement_mm:.0f} มม. "
            f"(ΔTCI={delta_tci:+.2f}), ยักไหล่ {drinking.peak_shoulder_hike_deg:.1f}° และก้มศีรษะลงหาแก้ว {drinking.head_drop_ratio*100:.0f}%"
        )
        pt_en = "Check home chair/table ergonomics first, lower cup water weight to stay below flexor-synergy threshold, and train trunk-stabilized reaching."
        pt_th = "ตรวจสอบความสูงโต๊ะ-เก้าอี้ที่บ้าน ลดปริมาณน้ำในแก้วให้อยู่ต่ำกว่าเกณฑ์กระตุ้นการเกร็งร่วม และฝึกเอื้อมแขนโดยคุมลำตัวให้ตรง"
        cg_en = "Use a firm dining chair (not a low soft sofa), keep their back gently against the backrest, and start with a quarter-full light plastic cup."
        cg_th = "ให้นั่งเก้าอี้รับประทานอาหารพนักพิงตรง (หลีกเลี่ยงโซฟาเตี้ยนิ่ม) พิงหลังเบาๆ และเริ่มฝึกด้วยแก้วพลาสติกเบาที่ใส่น้ำเพียง 1 ใน 4"
    elif capacity_score >= 58.0 and low_transfer_non_use:
        quad = "Q2_LEARNED_NON_USE_TRANSFER_GAP"
        lbl_en = "Quadrant 2: Learned Non-Use / Exercise-to-ADL Transfer Gap"
        lbl_th = "กลุ่มที่ 2: ภาวะไม่ยอมใช้แขนข้างอ่อนแรงในชีวิตจริง (Learned Non-Use)"
        sev = "amber"
        explanations_en.append(
            f"Strong structured exercise capacity ({capacity_score:.0f}/100), yet low real-world ADL recruitment "
            f"(RUR={mean_rur:.2f}, habitual use={hab.daily_paretic_use_pct:.0f}%)."
        )
        explanations_th.append(
            f"ผู้ป่วยทำกายภาพบำบัดได้ดี ({capacity_score:.0f}/100) แต่ยังนำแขนข้างอ่อนแรงไปใช้จริงในกิจวัตรประจำวันน้อย "
            f"(RUR={mean_rur:.2f}, การใช้งานจริง {hab.daily_paretic_use_pct:.0f}%)"
        )
        pt_en = "Shift focus from isolated ROM drills to task-specific ADL transfer, graded cup loading, or modified CIMT behavioral contract."
        pt_th = "ปรับแผนจากการฝึกขยับข้อต่อแบบแยกส่วน ไปสู่การฝึกกิจวัตรจริงแบบไล่ระดับความยาก หรือใช้หลัก mCIMT เพื่อลดภาวะไม่ยอมใช้แขน"
        cg_en = "Avoid doing everything for them—place a lightweight cup on a non-slip mat slightly toward their affected side and allow 10 extra seconds."
        cg_th = "หลีกเลี่ยงการทำให้ทั้งหมด ลองวางแก้วน้ำหนักเบาบนแผ่นกันลื่นเยื้องมาฝั่งแขนอ่อนแรง และให้เวลาผู้ป่วยเริ่มหยิบเองเพิ่มอีก 10 วินาที"
    elif capacity_score >= 58.0 and fti >= 66.0:
        quad = "Q1_TRUE_MOTOR_RESTITUTION"
        lbl_en = "Quadrant 1: True Motor Restitution & Functional Translation"
        lbl_th = "กลุ่มที่ 1: การฟื้นตัวของระบบประสาทและการนำไปใช้จริงดีเยี่ยม"
        sev = "green"
        explanations_en.append(
            f"High exercise capacity ({capacity_score:.0f}/100) cleanly translates into smooth drinking (SPARC={drinking.sparc_smoothness:.2f}) "
            f"with minimal trunk compensation ({drinking.trunk_displacement_mm:.0f} mm)."
        )
        explanations_th.append(
            f"ความสามารถในการออกกำลังกาย ({capacity_score:.0f}/100) ถ่ายทอดสู่การดื่มน้ำได้อย่างนุ่มนวล (SPARC={drinking.sparc_smoothness:.2f}) "
            f"และมีการโน้มลำตัวชดเชยต่ำมาก ({drinking.trunk_displacement_mm:.0f} มม.)"
        )
        pt_en = "Progress rehabilitation complexity: increase cup fill volume, extend reach distance, or introduce fine spoon/comb OT goals."
        pt_th = "สามารถเพิ่มระดับความท้าทายได้ เช่น เพิ่มปริมาณน้ำในแก้ว เพิ่มระยะเอื้อม หรือเพิ่มเป้าหมายการใช้ช้อนและหวีผมกับนักกิจกรรมบำบัด"
        cg_en = "Great functional progress! Encourage independent daily use of the affected arm for light meals and two-handed table tasks."
        cg_th = "พัฒนาการดีมาก ควรส่งเสริมให้ผู้ป่วยใช้แขนข้างที่ฟื้นตัวช่วยหยิบจับแก้วน้ำและพับผ้าสองมือในชีวิตประจำวันอย่างต่อเนื่อง"
    else:
        quad = "Q3_MOTOR_IMPAIRMENT_BOTTLENECK"
        lbl_en = "Quadrant 3: Primary Motor Impairment Bottleneck"
        lbl_th = "กลุ่มที่ 3: ข้อจำกัดหลักจากกำลังกล้ามเนื้อและการควบคุมการเคลื่อนไหว"
        sev = "amber"
        explanations_en.append(
            f"Both unloaded capacity ({capacity_score:.0f}/100) and real-object ADL execution (FTI={fti:.0f}/100) remain limited, "
            "pointing to foundational neuromuscular weakness rather than behavioral non-use."
        )
        explanations_th.append(
            f"ทั้งความสามารถในการฝึก ({capacity_score:.0f}/100) และการใช้ในกิจวัตรจริง ({fti:.0f}/100) ยังมีข้อจำกัด "
            "บ่งชี้ว่าต้องฟื้นฟูกำลังกล้ามเนื้อและการควบคุมข้อต่อพื้นฐานก่อน"
        )
        pt_en = "Prioritize gravity-supported tabletop reaching slides, active-assisted ROM, and distal hand stabilization tasks before full anti-gravity lifts."
        pt_th = "เน้นการฝึกลากแขนบนโต๊ะแบบลดแรงโน้มถ่วง การช่วยขยับข้อต่อ และฝึกวางมือช่วยพยุงวัตถุก่อนเริ่มยกต้านแรงโน้มถ่วง"
        cg_en = "Focus on gentle tabletop towel-sliding and two-handed object stabilizing without rushing heavy lifts."
        cg_th = "เน้นฝึกเลื่อนผ้าเบาๆ บนโต๊ะและวางมือข้างอ่อนแรงช่วยจับประคองจานหรือผ้า โดยไม่ต้องรีบยกของหนัก"

    if bimanual is not None:
        explanations_en.append(
            f"Bimanual towel fold role: {bimanual.paretic_bimanual_role.replace('_', ' ')} "
            f"(AURA path share={bimanual.aura_path_share*100:.1f}%, temporal coupling r={bimanual.bimanual_velocity_coupling_r:.2f})."
        )
        explanations_th.append(
            f"บทบาทในการพับผ้าสองมือ: {bimanual.paretic_bimanual_role} "
            f"(สัดส่วนการใช้งานแขนข้างอ่อนแรง {bimanual.aura_path_share*100:.1f}%, ความสัมพันธ์การขยับสองมือ r={bimanual.bimanual_velocity_coupling_r:.2f})"
        )

    return FunctionalTranslationReport(
        exercise_capacity_score=round(capacity_score, 1),
        adl_functional_quality_score=round(adl_quality, 1),
        functional_translation_index=round(fti, 1),
        shoulder_rur=round(shoulder_rur, 3),
        elbow_rur=round(elbow_rur, 3),
        mean_rur=round(mean_rur, 3),
        aura_composite=round(aura_comp, 3),
        delta_tci=round(delta_tci, 3),
        delta_trunk_lean_deg=round(delta_trunk_lean, 2),
        delta_shoulder_hike_deg=round(delta_sh_hike, 2),
        delta_sparc_smoothness=round(delta_sparc, 3),
        drinking_trunk_disp_mm=round(drinking.trunk_displacement_mm, 1),
        drinking_head_drop_ratio=round(drinking.head_drop_ratio, 3),
        trajectory_quadrant=quad,
        trajectory_label_en=lbl_en,
        trajectory_label_th=lbl_th,
        severity_level=sev,
        glassbox_attributions=attributions,
        clinical_explanation_en=tuple(explanations_en),
        clinical_explanation_th=tuple(explanations_th),
        clinician_action_en=pt_en,
        clinician_action_th=pt_th,
        caregiver_nudge_en=cg_en,
        caregiver_nudge_th=cg_th,
        delta_vs_discharge=deltas_dc,
    )
