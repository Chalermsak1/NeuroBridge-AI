# NeuroBridge AI — Master Dataset Catalog & Schema Reference

All core public datasets required for **NeuroBridge AI** (post-stroke compensatory posture detection, RGB upper-limb rehabilitation video pose tracking, real-world ADL arm/hand-state kinematics, and movement quality scoring) are organized in this `data/` directory.

---

## 1. Summary of Retrieved Datasets on Disk

| Folder | Dataset Name | Role in NeuroBridge AI | Volume on Disk | Subjects & Modality |
| :--- | :--- | :--- | :---: | :--- |
| `trspd/` | **Toronto Rehab Stroke Pose Dataset (TRSPD)** | **Component 1:** Post-stroke seated upper-limb reaching & **frame-level compensatory posture detection** | ~75 MB (deduplicated) | **9 stroke survivors (`P01–P09`) + 10 healthy controls (`H01–H10`)**; **70,845 frames** of 25-joint 3D skeletons + frame-level compensation labels |
| `mendeley_stroke_videos/` | **Upper-Limb Stroke Rehabilitation Exercise Video Dataset (2026)** | **Component 1 & End-to-End CV Testing:** Real webcam/mobile RGB `.mp4` videos for `MediaPipe Pose + Hand` pipeline testing | ~1.25 GB | **491 RGB `.mp4` video clips** across **10 subjects × 4 hemiplegic upper-limb exercises** (`complete` vs. `incomplete` execution) |
| `adl_kinematics/` | **Proximal Upper-Limb Kinematics & Hand-State Labels During ADLs** *(Zenodo 24460509 & 3713449)* | **Components 2 & 3:** Synchronized shoulder/elbow + 75 finger-angle channels + grasp states across **Drinking, Eating, Grooming, Manipulation & Shelf Reach** | ~414 MB *(5 CSVs; script fetches all 19 on demand)* | 100 Hz shoulder/elbow kinematics + MANUS 25-node hand angles + `IDLE`/`OPEN`/`CLOSE` labels in **paired unimpaired (`S04.csv`) vs. impaired (`S04_imp.csv`)** conditions |
| `intellirehabds/` | **IntelliRehabDS (IRDS)** *(Zenodo 4610859)* | **Components 1 & 4:** 3D skeleton movement quality assessment (including **seated `chair` and `wheelchair`** patients) | ~550 MB | **29 subjects (15 patients, 14 controls)**; **2,589 simplified + 2,589 raw** 25-joint 3D sequences across 9 rehab gestures (`correct` vs. `incorrect`) |
| `ui_prmd/` | **UI-PRMD** *(University of Idaho Physical Rehab Movements)* | **Component 4:** Continuous movement quality scoring & dimensionality reduction baselines | ~91 MB | **10 subjects × 10 rehab movements** (`Data_Correct.csv` & `Data_Incorrect.csv`, 117-D Vicon/Kinect angles + quality labels) |
| `strokerehab_nyu/` | **NYU StrokeRehab / PrimSeq Benchmark** | **Components 2 & 3:** Sub-second ADL functional primitive sequence modeling (*Reach, Transport, Reposition, Stabilize, Idle*) | ~1 MB *(code + staging folder)* | Official `seq2seq_hrar` NeurIPS modeling codebase + `raw/` folder staged for SimTK credentialed DataShare zips (see Section 3) |

---

## 2. Verified Schemas, Label Codes & Data Hygiene Fixes Applied

### A. `trspd/` — Toronto Rehab Stroke Pose Dataset
- **Path:** `data/trspd/raw_data/data_new/<SubjectID>/<TaskName>/`
  - `Joint_Positions.csv`: `25 * N_frames` rows × `3` columns (`X, Z, Y` in meters, Kinect v2 25-joint order).
  - `Labels.csv`: `N_frames` integer codes verified against scripted tasks:
    - `1` = **Normal seated reaching posture (No compensation)**
    - `2` = **Shoulder Elevation ("Shoulder Hiking" compensation)**
    - `3` = **Trunk Rotation compensation**
    - `4` = **Lean Forward (Anterior Trunk Flexion compensation)**
- **Data Hygiene Fix Applied:** Removed the byte-identical duplicate `raw_data/robot/data_new` copy packaged inside the upstream archive (which otherwise causes 100% train/test leakage if loaded with recursive globs), and replaced the legacy Python 2 `load_data.py` with a Python 3 loader in `data/loaders.py`.
- **Anti-Leakage Split Rule:** Always split by `subject_id` (e.g., Leave-One-Stroke-Subject-Out across `P01–P09`), **never** random frame splitting.

### B. `mendeley_stroke_videos/` — Upper-Limb Stroke Rehab RGB Video Dataset
- **Path:** `data/mendeley_stroke_videos/videos/<Subject>_<Exercise>_<Status>_<Rep>.mp4`
  - `Subject`: `01` to `10`
  - `Exercise`: `01` (tabletop water-bottle lift), `02` (tabletop forearm flexion/raise), `03` (wrist extension/flexion over support), `04` (finger extension/hand opening & closing)
  - `Status`: `00` = **Incomplete / impaired execution**, `01` = **Complete execution** (verified visually & kinematically across all 4 exercises)
  - `Rep`: `01` to `15`
- **Data Hygiene Fix Applied:** In the upstream Mendeley repository (`DOI: 10.17632/49h9dcwx5v.1`), 10 clips inside the `Incomplete` folder (`folder_id: 2a7bfc5f-...`) for Subject `04` Exercise `02` were misnamed `04_02_00_01..10.mp4`, colliding with the 10 `Complete` clips. Using the upstream folder UUID metadata, all 10 collisions were disambiguated and saved accurately as `04_02_01_01..10.mp4`, recovering **all 491/491 clips**.

### C. `adl_kinematics/` — Upper-Limb & Hand-State ADL Kinematics (`Zenodo 24460509`)
- **Path:** `data/adl_kinematics/S01.csv`, `S02.csv`, `S04.csv` (unimpaired), `S04_imp.csv`, `S08_imp.csv` (simulated upper-limb impairment).
  - *To fetch all remaining subjects (~930 MB extra) at any time, run:* `python3 data/download_adl_and_videos.py --all-adl`
- **88 Columns (100 Hz):**
  - `subject`, `task` (`Drinking`, `Eating`, `Self_Grooming`, `Self_GroomingNOobj`, `Manipulation`, `Shelf_reach`), `repetition`, `sample_idx`
  - `angle_1..angle_4` (deg): Shoulder abduction/adduction, shoulder flexion/extension, shoulder internal/external rotation, elbow flexion/extension
  - `vel_1..vel_4` (deg/s): Corresponding joint angular velocities
  - `hand_angle_1..hand_angle_75` (deg): 25-node MANUS hand joint angles
  - `label`: Sample-wise hand grasp state (`0` = `IDLE`, `1` = `OPEN`, `2` = `CLOSE`)
- Also includes `PostStroke_ULF_in_ADL_Task_Description.docx` from **Zenodo 3713449** (*Post-stroke upper limb kinematics of 30 daily living tasks*).

### D. `intellirehabds/` — IntelliRehabDS (`Zenodo 4610859`)
- **Path:** `data/intellirehabds/SkeletonData/` (`RawData/` and `Simplified/`)
- **Filename schema:** `<SubjectID>_<DateID>_<GestureLabel 0-8>_<Repetition>_<CorrectLabel 1=correct, 2=incorrect>_<Position: chair|wheelchair|stand>.txt`
- **Simplified format:** `N_frames × 75` floats (`25 Kinect v2 joints × 3D coordinates`).

---

## 3. Adding Optional Credentialed SimTK `StrokeRehab` Files (3-Click Guide)

Because SimTK requires an individual user account login and Data Use Agreement acceptance for patient data downloads (`https://simtk.org/projects/primseq`), those files are not fetched anonymously:
1. On the open SimTK `PrimSeq` page, sign in (free account) and navigate to **Downloads $\rightarrow$ Data Share $\rightarrow$ View** (`https://simtk.org/plugins/datashare/?group_id=2269`).
2. Download **`StrokeRehab - Video extracted features`** (and optionally **`StrokeRehab`** IMU primitives).
3. Drop the downloaded archives into `data/strokerehab_nyu/raw/`. The official sequence-to-sequence benchmark codebase is already cloned alongside it in `data/strokerehab_nyu/seq2seq_hrar/`.

---

## 4. Quick Verification Command

Run the unified Python 3 loader check at any time from the project root:

```bash
python3 data/loaders.py
```
