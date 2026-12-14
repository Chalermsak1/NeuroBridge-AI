# NeuroBridge AI

**Calibrated Tabletop Functional Kinematics & Explainable Exercise-to-ADL Stroke Recovery Monitoring**

NeuroBridge AI is an AI-powered clinical decision-support system designed to bridge post-discharge stroke rehabilitation and real-world **Activities of Daily Living (ADLs)** using a commodity smartphone camera and a printable fiducial tabletop placemat.

Rather than simply counting exercise repetitions, NeuroBridge AI directly addresses the **WHO ICF Capacity-vs-Performance gap** and **learned non-use**—helping physical therapists (PTs), occupational therapists (OTs), and physicians distinguish **true neurological motor restitution** from **maladaptive compensatory strategies** (such as trunk leaning, shoulder hiking, or unaffected-hand substitution) during the critical 6-month post-stroke recovery window.

> **Clinical Disclaimer:** NeuroBridge AI is designed to support, not replace, licensed physical therapists, occupational therapists, or physicians. All clinical assessments and treatment decisions remain under qualified healthcare supervision.

---

## Glass-Box Clinical Visuals

| Live 21-Keypoint Distal Hand & Bottle-Lift Overlay | Real Post-Stroke Survivor Posture Verification (`TRSPD` P05) |
| :---: | :---: |
| ![Glass-Box Bottle Lift](assets/demo_outputs/glassbox_bottle_lift.png) | ![Glass-Box Stroke Survivor P05](assets/demo_outputs/glassbox_stroke_P05.png) |

---

## Core Architecture (Stages 1–6)

1. **Stage 1 — Calibrated Tabletop Micro-Lab & Canonical Kinematics (`src/calibration/`, `src/kinematics/`):**
   - **Printable A3 `ArUco` Placemat (`assets/neurobridge_tabletop_mat_A3.png`):** Four `DICT_4X4_50` corner fiducials solve 3D camera extrinsics (`cv2.solvePnP`) to `<1.6 mm` position accuracy across 0°–45° viewpoints and verify home chair-vs-table ergonomic height.
   - **Canonical 15-Joint Upper-Body Frame & Conditioning:** Harmonizes `Kinect v2` and `MediaPipe` coordinates with table-safe resting-pelvis normalization, `<150 ms` spline dropout repair + long-occlusion masking, metric-tuned `1-Euro` and `6 Hz` zero-phase Butterworth filters, and SRRR smoothness metrics (`SPARC`, `NMU`, `TCI`).
2. **Stage 2 — Post-Stroke Compensation & Clinical Safety AI (`src/models/compensation/`):**
   - Class-balanced `XGBoost` temporal posture classifier detecting Normal Posture, Shoulder Elevation, Trunk Axial Rotation, and Forward Trunk Lean.
   - Clinical guardrails enforcing PT discharge pain (`VAS`), hemiplegic shoulder subluxation impingement ceilings, bilateral wrist self-assistance disambiguation, caregiver-in-frame alerts, and velocity-arrest ("spastic catch") screening.
3. **Stage 3 — Monocular RGB Distal Hand & Seated Rehab Validation (`src/models/exercise_quality/`):**
   - Palm-length-normalized 21-keypoint `MediaPipe HandLandmarker` extractor + subject-independent ensemble across tabletop water-bottle lift, forearm raise, wrist flexion/extension, and finger opening/closing videos.
4. **Stage 4 — SRRR 3D Drinking Task, Bimanual Towel Fold & Flexor Synergy Engine (`src/models/adl_engine/`):**
   - 5-phase international **SRRR II Consensus 3D Drinking Task** segmenter (*Reach → Forward Transport → Drink → Back Transport → Return Hand*) with NYU `PrimSeq` Levenshtein Edit Score & `AER`.
   - **Bimanual Towel Fold `AURA` analyzer** (`active_manipulator` / `passive_stabilizer` / `excluded_non_use`) and **Proximal-to-Distal Hand-State & Flexor Synergy** model trained on 100 Hz real-world ADL sequences.
5. **Stage 5 — Explainable Exercise-to-ADL Translation Engine (`src/translation/`):**
   - Computes ROM Utilization Ratio (`RUR`), Compensation Amplification Delta (`ΔTCI`, `ΔShoulderHike`, `ΔHeadDrop`), Smoothness Transfer (`ΔSPARC`), `AURA`, and glass-box additive **Functional Translation Index (`FTI`)** attributions across 4 clinical quadrants + safety alerts (bilingual English & Thai).
6. **Stage 6 — 45-Second Zero-EHR QR Clinical SOAP Card & Workbench (`src/app/`):**
   - Generates a scannable `<400 B` **Zero-EHR QR Code** and printable bilingual **EN / TH Clinical SOAP Triage Card** (`assets/demo_outputs/soap_card_NB-IMC-0118.html`), served via **FastAPI** and an interactive **Streamlit** clinical & home workbench.

---

## Verified Anti-Leakage Benchmark Results

All evaluations use strict subject-disjoint cross-validation (**zero subject or frame leakage**):

| Stage & Benchmark | Validation Protocol | Key Result | Report |
| :--- | :--- | :--- | :--- |
| **Stage 1: Tabletop `ArUco` 3D Calibration** | 0°, 30°, 45° viewpoints (950 mm range) | **`<1.6 mm`** camera position error, **`<0.1°`** angle error | `tests/test_stages_1_to_3.py` |
| **Stage 2: Post-Stroke Compensation (`TRSPD`)** | 19-Fold Leave-One-Subject-Out (70,845 frames) | **`0.8666` ROC-AUC** overall; **`81.0%`** acc / **`0.7204` AUC** on unseen stroke survivors (`P01–P09`) | [`benchmarks/stage2_trspd_loso_metrics.json`](benchmarks/stage2_trspd_loso_metrics.json) |
| **Stage 3: 491 RGB Stroke Exercise Videos** | 10-Fold Leave-One-Subject-Out (Subjects `01–10`) | **`99.8%`** extraction, **`96.53%`** accuracy, **`0.9932` ROC-AUC** | [`benchmarks/stage3_rgb_validation_metrics.json`](benchmarks/stage3_rgb_validation_metrics.json) |
| **Stage 3: Seated `IntelliRehabDS` (`chair`/`wheelchair`)** | 5-Fold Subject GroupKFold (1,205 seated trials) | **`88.63%`** accuracy, **`0.9222` F1**, **`0.9347` ROC-AUC** | [`benchmarks/stage3_rgb_validation_metrics.json`](benchmarks/stage3_rgb_validation_metrics.json) |
| **Stage 4: 100 Hz ADL Impairment & Hand-State** | Person-Disjoint CV (636 ADL repetitions) | **`0.9078` ROC-AUC** impairment detection; **`0.7437` PrimSeq Edit Score** hand-state | [`benchmarks/stage4_adl_synergy_metrics.json`](benchmarks/stage4_adl_synergy_metrics.json) |

---

## Quickstart

### 1. Environment & Model Bundles

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r pyproject.toml
bash scripts/setup_models.sh
```

### 2. Run Verification Suite

```bash
.venv/bin/pytest -v
```

### 3. Launch Interactive Bilingual Clinical Workbench & FastAPI Service

```bash
# Interactive Bilingual (EN / TH) Streamlit Dashboard
PYTHONPATH=.:src .venv/bin/streamlit run src/app/dashboard.py

# FastAPI Clinical Inference & QR SOAP API (http://localhost:8000/docs)
PYTHONPATH=.:src .venv/bin/uvicorn app.backend_api:app --reload --port 8000
```

### 4. Optional: Re-Download Raw Third-Party Datasets

See [`data/README.md`](data/README.md) for full schemas, citations, and instructions to fetch `TRSPD`, `Mendeley 491 RGB Videos`, `Zenodo 24460509 ADL Kinematics`, `IntelliRehabDS`, `UI-PRMD`, and credentialed `SimTK StrokeRehab` archives.
