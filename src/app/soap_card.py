"""
Stage 6A: Bilingual (EN / TH) 45-Second Zero-EHR QR Clinical SOAP Triage Card
=============================================================================
Generates a compact, scannable QR payload + self-contained printable HTML SOAP
triage summary designed for overcrowded outpatient PT/OT departments (including
Thailand's 6-month Stroke Intermediate Care [IMC] follow-up workflow) with zero
hospital EHR integration required on Day 1.
"""

from __future__ import annotations

import base64
import html
import io
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import qrcode

from models.adl_engine.bimanual_towel import BimanualTowelAnalysis
from models.adl_engine.srrr_drinking import SRRRDrinkingAnalysis
from models.compensation.safety import ClinicalSafetyReport
from translation.comparator import DailyHabitInput, FunctionalTranslationReport


@dataclass(frozen=True)
class PatientSessionMeta:
    patient_code: str = "NB-IMC-0042"
    affected_side: str = "right"
    weeks_post_discharge: int = 6
    session_date: str = ""
    clinician_name: str = "PT / OT IMC Clinic"


def build_qr_compact_payload(
    meta: PatientSessionMeta,
    report: FunctionalTranslationReport,
    drinking: SRRRDrinkingAnalysis,
    habit: DailyHabitInput,
    safety: ClinicalSafetyReport | None = None,
) -> dict[str, object]:
    """Build a compact (<550 byte) clinically structured JSON payload for QR encoding."""
    return {
        "v": "NB1",
        "id": meta.patient_code,
        "wk": meta.weeks_post_discharge,
        "side": meta.affected_side[0].upper(),
        "dt": meta.session_date or datetime.now().strftime("%Y-%m-%d"),
        "quad": report.trajectory_quadrant,
        "sev": report.severity_level,
        "cap": report.exercise_capacity_score,
        "adl": report.adl_functional_quality_score,
        "fti": report.functional_translation_index,
        "rur": report.mean_rur,
        "aura": report.aura_composite,
        "tmm": drinking.trunk_displacement_mm,
        "dtci": report.delta_tci,
        "hike": drinking.peak_shoulder_hike_deg,
        "sparc": drinking.sparc_smoothness,
        "drk_s": drinking.total_movement_time_sec,
        "pain": habit.pain_vas_0_10,
        "fatg": habit.fatigue_0_10,
        "safe": (safety.safe_to_continue if safety is not None else habit.pain_vas_0_10 < 5),
    }


def generate_qr_png_bytes(payload: dict[str, object]) -> bytes:
    """Encode the compact SOAP payload into a crisp PNG QR code."""
    encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=True)
    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=8,
        border=2,
    )
    qr.add_data(encoded)
    qr.make(fit=True)
    img = qr.make_image(fill_color="#0f172a", back_color="white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def render_soap_triage_html(
    meta: PatientSessionMeta,
    report: FunctionalTranslationReport,
    drinking: SRRRDrinkingAnalysis,
    habit: DailyHabitInput,
    bimanual: BimanualTowelAnalysis | None = None,
    safety: ClinicalSafetyReport | None = None,
    lang: str = "both",  # "en" | "th" | "both"
) -> tuple[str, bytes, dict[str, object]]:
    """
    Generate self-contained HTML for the 45-second Clinical SOAP Triage Card,
    along with raw QR PNG bytes and the compact JSON payload.
    """
    payload = build_qr_compact_payload(meta, report, drinking, habit, safety)
    qr_bytes = generate_qr_png_bytes(payload)
    qr_b64 = base64.b64encode(qr_bytes).decode("ascii")

    sev_colors = {
        "green": ("#15803d", "#dcfce7", "#86efac"),
        "amber": ("#b45309", "#fef3c7", "#fcd34d"),
        "red": ("#b91c1c", "#fee2e2", "#fca5a5"),
    }
    fg, bg, bd = sev_colors.get(report.severity_level, sev_colors["amber"])

    title_line = {
        "en": report.trajectory_label_en,
        "th": report.trajectory_label_th,
        "both": f"{report.trajectory_label_en}<br><span style='font-size:0.9em;font-weight:500'>{report.trajectory_label_th}</span>",
    }.get(lang, report.trajectory_label_en)

    explanations = []
    if lang in ("en", "both"):
        explanations.extend(report.clinical_explanation_en)
    if lang in ("th", "both"):
        explanations.extend(report.clinical_explanation_th)
    expl_html = "".join(f"<li>{html.escape(item)}</li>" for item in explanations)

    pt_action = (
        f"{html.escape(report.clinician_action_en)}<br><span style='color:#475569'>{html.escape(report.clinician_action_th)}</span>"
        if lang == "both"
        else html.escape(report.clinician_action_th if lang == "th" else report.clinician_action_en)
    )
    cg_nudge = (
        f"{html.escape(report.caregiver_nudge_en)}<br><span style='color:#475569'>{html.escape(report.caregiver_nudge_th)}</span>"
        if lang == "both"
        else html.escape(report.caregiver_nudge_th if lang == "th" else report.caregiver_nudge_en)
    )

    attr_rows = "".join(
        f"<tr><td>{html.escape(k)}</td><td style='text-align:right;font-weight:600;color:{'#15803d' if v >= 0 else '#b91c1c'}'>{v:+.2f}</td></tr>"
        for k, v in report.glassbox_attributions.items()
    )

    delta_html = ""
    if report.delta_vs_discharge:
        delta_items = "".join(
            f"<span class='chip'>{html.escape(k.replace('_', ' '))}: <b>{v:+.2f}</b></span>"
            for k, v in report.delta_vs_discharge.items()
        )
        delta_html = f"<div style='margin-top:8px'><b>Δ vs. Hospital Discharge Baseline:</b> {delta_items}</div>"

    safety_flags_html = ""
    if safety is not None and safety.clinical_flags:
        s_items = "".join(f"<li>{html.escape(fl)}</li>" for fl in safety.clinical_flags)
        safety_flags_html = f"<div class='safety-box'><b>Clinical Safety Guardrails:</b><ul>{s_items}</ul></div>"

    biman_text = (
        f"{bimanual.paretic_bimanual_role} (AURA {bimanual.aura_path_share*100:.1f}%, coupling r={bimanual.bimanual_velocity_coupling_r:.2f})"
        if bimanual is not None
        else f"Habitual self-report {habit.daily_paretic_use_pct:.0f}%"
    )

    doc_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>NeuroBridge AI — 45-Second Clinical SOAP Triage Card ({html.escape(meta.patient_code)})</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Sarabun", "Segoe UI", sans-serif; background:#f8fafc; color:#0f172a; margin:0; padding:20px; }}
  .card {{ max-width:900px; margin:0 auto; background:#ffffff; border:1px solid #cbd5e1; border-radius:14px; padding:22px 26px; box-shadow:0 6px 20px rgba(15,23,42,0.06); }}
  .header {{ display:flex; justify-content:space-between; align-items:flex-start; border-bottom:2px solid #e2e8f0; padding-bottom:14px; gap:16px; }}
  .badge {{ background:{bg}; color:{fg}; border:1px solid {bd}; border-radius:10px; padding:10px 14px; margin:14px 0; font-weight:700; font-size:1.05em; }}
  .grid {{ display:grid; grid-template-columns:repeat(4, 1fr); gap:10px; margin:12px 0; }}
  .kpi {{ background:#f1f5f9; border-radius:10px; padding:10px 12px; }}
  .kpi .lbl {{ font-size:0.78em; color:#475569; text-transform:uppercase; }}
  .kpi .val {{ font-size:1.45em; font-weight:800; color:#0f172a; margin-top:2px; }}
  .soap-sec {{ margin-top:14px; border-left:4px solid #2563eb; padding-left:12px; }}
  .soap-sec h3 {{ margin:0 0 6px 0; font-size:0.95em; color:#1e3a8a; text-transform:uppercase; letter-spacing:0.03em; }}
  table {{ width:100%; border-collapse:collapse; font-size:0.9em; margin-top:6px; }}
  th, td {{ border-bottom:1px solid #e2e8f0; padding:6px 8px; text-align:left; }}
  .chip {{ display:inline-block; background:#e2e8f0; border-radius:6px; padding:2px 8px; margin:2px 4px 2px 0; font-size:0.84em; }}
  .safety-box {{ background:#fef2f2; border:1px solid #fca5a5; border-radius:8px; padding:8px 12px; margin-top:10px; color:#991b1b; font-size:0.9em; }}
  .footer {{ margin-top:16px; font-size:0.78em; color:#64748b; border-top:1px solid #e2e8f0; padding-top:8px; }}
</style>
</head>
<body>
<div class="card">
  <div class="header">
    <div>
      <div style="font-size:0.8em;font-weight:700;color:#2563eb;letter-spacing:0.06em;">NEUROBRIDGE AI · 45-SECOND IMC CLINICAL TRIAGE CARD</div>
      <h1 style="margin:4px 0 4px 0;font-size:1.45em;">Patient {html.escape(meta.patient_code)} — Post-Stroke Week {meta.weeks_post_discharge}</h1>
      <div style="font-size:0.88em;color:#475569;">Affected Side: <b>{html.escape(meta.affected_side.title())}</b> &nbsp;|&nbsp; Date: <b>{html.escape(str(payload['dt']))}</b> &nbsp;|&nbsp; Supervising Team: {html.escape(meta.clinician_name)}</div>
    </div>
    <div style="text-align:center;">
      <img src="data:image/png;base64,{qr_b64}" width="118" height="118" alt="Zero-EHR Clinical QR" style="border:1px solid #cbd5e1;border-radius:8px;" />
      <div style="font-size:0.7em;color:#475569;margin-top:2px;">Zero-EHR Scan ({len(json.dumps(payload))} B)</div>
    </div>
  </div>

  <div class="badge">{title_line}</div>

  <div class="grid">
    <div class="kpi"><div class="lbl">Exercise Capacity</div><div class="val">{report.exercise_capacity_score:.0f}<span style="font-size:0.55em;color:#64748b">/100</span></div></div>
    <div class="kpi"><div class="lbl">Functional Translation (FTI)</div><div class="val">{report.functional_translation_index:.0f}<span style="font-size:0.55em;color:#64748b">/100</span></div></div>
    <div class="kpi"><div class="lbl">Drinking Trunk Lean</div><div class="val">{drinking.trunk_displacement_mm:.0f}<span style="font-size:0.55em;color:#64748b"> mm</span></div></div>
    <div class="kpi"><div class="lbl">ROM Transfer (RUR)</div><div class="val">{report.mean_rur*100:.0f}<span style="font-size:0.55em;color:#64748b">%</span></div></div>
  </div>

  <div class="soap-sec">
    <h3>S — Subjective (Home Symptoms &amp; Habitual Use)</h3>
    <div>Pain (VAS): <b>{habit.pain_vas_0_10}/10</b> &nbsp;|&nbsp; Post-Stroke Fatigue: <b>{habit.fatigue_0_10}/10</b> &nbsp;|&nbsp; Reported Daily Paretic Arm Use: <b>{habit.daily_paretic_use_pct:.0f}%</b></div>
  </div>

  <div class="soap-sec">
    <h3>O — Objective (Calibrated Tabletop Triad: Unloaded vs. SRRR Drinking + Bimanual)</h3>
    <table>
      <tr><th>Clinical Biomarker</th><th>Measured Value</th><th>Clinical Reference</th></tr>
      <tr><td>SRRR 3D Drinking Time &amp; Phases</td><td><b>{drinking.total_movement_time_sec:.2f} s</b> (Edit Score {drinking.expected_sequence_edit_score:.2f})</td><td>Healthy ~4–6 s; 5 phases</td></tr>
      <tr><td>Movement Smoothness (SPARC / NMU)</td><td><b>SPARC {drinking.sparc_smoothness:.2f}</b> · <b>{drinking.nmu_total} units</b> (ΔSPARC {report.delta_sparc_smoothness:+.2f})</td><td>Closer to 0 / fewer units = smoother</td></tr>
      <tr><td>Compensation Amplification (ΔTCI / Hike / Head-Drop)</td><td><b>ΔTCI {report.delta_tci:+.2f}</b> · Hike <b>{drinking.peak_shoulder_hike_deg:.1f}°</b> · Head-Drop <b>{drinking.head_drop_ratio*100:.0f}%</b></td><td>Flag if Trunk &gt;95 mm or ΔTCI &gt;0.16</td></tr>
      <tr><td>Bimanual Towel Fold Engagement</td><td><b>{html.escape(biman_text)}</b></td><td>&ge;30% active; &lt;8% non-use alert</td></tr>
    </table>
    {delta_html}
    {safety_flags_html}
  </div>

  <div class="soap-sec">
    <h3>A — Assessment (Glass-Box Explainable Attributions)</h3>
    <ul style="margin:4px 0 8px 18px;padding:0;font-size:0.92em;">{expl_html}</ul>
    <table><tr><th>FTI Glass-Box Factor</th><th style="text-align:right">Points</th></tr>{attr_rows}</table>
  </div>

  <div class="soap-sec">
    <h3>P — Plan (Clinician Decision Support &amp; Caregiver Tabletop Nudge)</h3>
    <div style="font-size:0.92em;margin-bottom:6px;"><b>PT / OT Action:</b> {pt_action}</div>
    <div style="font-size:0.92em;"><b>Caregiver Setup Tip:</b> {cg_nudge}</div>
  </div>

  <div class="footer">
    <b>Clinical Decision Support Disclaimer:</b> NeuroBridge AI supports, and never replaces, licensed physical therapists, occupational therapists, or physicians. All clinical treatment adjustments remain under qualified professional supervision.
  </div>
</div>
</body>
</html>"""
    return doc_html, qr_bytes, payload


def save_soap_triage_artifacts(
    output_dir: Path | str,
    meta: PatientSessionMeta,
    report: FunctionalTranslationReport,
    drinking: SRRRDrinkingAnalysis,
    habit: DailyHabitInput,
    bimanual: BimanualTowelAnalysis | None = None,
    safety: ClinicalSafetyReport | None = None,
    lang: str = "both",
) -> dict[str, Path]:
    """Persist printable HTML SOAP card, scannable QR PNG, and compact JSON summary."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    doc_html, qr_bytes, payload = render_soap_triage_html(meta, report, drinking, habit, bimanual, safety, lang=lang)

    stem = f"soap_card_{meta.patient_code}"
    html_path = out / f"{stem}.html"
    qr_path = out / f"{stem}_qr.png"
    json_path = out / f"{stem}_payload.json"

    html_path.write_text(doc_html, encoding="utf-8")
    qr_path.write_bytes(qr_bytes)
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {"html": html_path, "qr_png": qr_path, "json": json_path}
