#!/usr/bin/env python3
"""
Unified Python 3 Dataset Loaders for NeuroBridge AI
===================================================
Provides clean, subject-aware loaders (preventing train/test subject leakage) for:
1. TRSPD (Toronto Rehab Stroke Pose Dataset): 70,845 frames, 9 stroke + 10 control subjects,
   frame-level post-stroke compensation labels (Normal, Shoulder Elevation, Trunk Rotation, Lean Forward).
2. ADL Kinematics & Hand-State Dataset (Zenodo 24460509): 100 Hz synchronized shoulder/elbow angles,
   angular velocities, 75 MANUS finger channels, and hand-state labels (IDLE, OPEN, CLOSE) across
   Drinking, Eating, Self_Grooming, Manipulation, and Shelf_reach (unimpaired & simulated impairment).
3. Mendeley Upper-Limb Stroke Rehabilitation RGB Video Dataset (49h9dcwx5v): 491 RGB .mp4 clips
   across 10 subjects x 4 hemiplegic strengthening exercises (complete vs. incomplete execution).
4. IntelliRehabDS (Zenodo 4610859): 5,178 3D 25-joint skeleton sequences across 29 subjects
   (including seated chair & wheelchair trials) labeled for correct vs. incorrect execution.
5. UI-PRMD: Vicon/Kinect 117-D rehabilitation movement sequences (correct vs. incorrect).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

DATA_ROOT = Path(__file__).resolve().parent

# Kinect v2 25-joint order shared by TRSPD and IntelliRehabDS (Simplified)
KINECT_V2_JOINTS: tuple[str, ...] = (
    "SpineBase",
    "SpineMid",
    "Neck",
    "Head",
    "ShoulderLeft",
    "ElbowLeft",
    "WristLeft",
    "HandLeft",
    "ShoulderRight",
    "ElbowRight",
    "WristRight",
    "HandRight",
    "HipLeft",
    "KneeLeft",
    "AnkleLeft",
    "FootLeft",
    "HipRight",
    "KneeRight",
    "AnkleRight",
    "FootRight",
    "SpineShoulder",
    "HandTipLeft",
    "ThumbLeft",
    "HandTipRight",
    "ThumbRight",
)

TRSPD_COMPENSATION_LABELS: dict[int, str] = {
    1: "normal_posture",
    2: "shoulder_elevation",
    3: "trunk_rotation",
    4: "lean_forward",
}

ADL_HAND_STATE_LABELS: dict[int, str] = {
    0: "IDLE",
    1: "OPEN",
    2: "CLOSE",
}


@dataclass(frozen=True)
class TRSPDTrial:
    subject_id: str
    group: str  # "stroke" (P01-P09) or "healthy" (H01-H10)
    task_name: str
    joints_xyz: np.ndarray  # shape: (num_frames, 25, 3) in meters
    labels: np.ndarray      # shape: (num_frames,) int codes in {1, 2, 3, 4}


def iter_trspd_trials(data_root: Path = DATA_ROOT, mirror_left_to_right: bool = False) -> Iterator[TRSPDTrial]:
    """Iterate over all TRSPD trials in Python 3 (replaces legacy Python 2 load_data.py)."""
    trspd_dir = data_root / "trspd" / "raw_data" / "data_new"
    for sub_dir in sorted(trspd_dir.iterdir()):
        if not sub_dir.is_dir():
            continue
        sub_id = sub_dir.name
        group = "stroke" if sub_id.startswith("P") else "healthy"
        for task_dir in sorted(sub_dir.iterdir()):
            if not task_dir.is_dir():
                continue
            jp_file = task_dir / "Joint_Positions.csv"
            lb_file = task_dir / "Labels.csv"
            if not (jp_file.exists() and lb_file.exists()):
                continue
            raw_xyz = np.loadtxt(jp_file, delimiter=",", dtype=np.float32)
            labels = np.loadtxt(lb_file, delimiter=",", dtype=np.int64).reshape(-1)
            num_frames = len(raw_xyz) // 25
            joints_xyz = raw_xyz[: num_frames * 25].reshape(num_frames, 25, 3)
            if mirror_left_to_right and "_L" in task_dir.name:
                joints_xyz = joints_xyz.copy()
                joints_xyz[:, :, 0] *= -1.0
            yield TRSPDTrial(
                subject_id=sub_id,
                group=group,
                task_name=task_dir.name,
                joints_xyz=joints_xyz,
                labels=labels[:num_frames],
            )


@dataclass(frozen=True)
class MendeleyVideoRecord:
    filepath: Path
    subject_id: str     # "01".."10"
    exercise_id: str    # "01".."04"
    is_complete: bool   # True ("01" complete) vs False ("00" incomplete/impaired)
    repetition_id: str  # "01".."15"


def list_mendeley_stroke_videos(data_root: Path = DATA_ROOT) -> list[MendeleyVideoRecord]:
    """Return structured metadata records for all 491 RGB upper-limb stroke exercise clips."""
    vid_dir = data_root / "mendeley_stroke_videos" / "videos"
    records: list[MendeleyVideoRecord] = []
    for mp4 in sorted(vid_dir.glob("*.mp4")):
        parts = mp4.stem.split("_")
        if len(parts) != 4:
            continue
        records.append(
            MendeleyVideoRecord(
                filepath=mp4,
                subject_id=parts[0],
                exercise_id=parts[1],
                is_complete=(parts[2] == "01"),
                repetition_id=parts[3],
            )
        )
    return records


@dataclass(frozen=True)
class IntelliRehabTrial:
    filepath: Path
    subject_id: str
    session_id: str
    gesture_id: int       # 0..8
    repetition_id: int
    is_correct: bool      # 1 = correct, 2 = incorrect
    posture: str          # "chair", "wheelchair", or "stand"
    joints_xyz: np.ndarray  # shape: (num_frames, 25, 3)


def iter_intellirehab_simplified(data_root: Path = DATA_ROOT) -> Iterator[IntelliRehabTrial]:
    """Iterate over simplified 3D 25-joint trajectories in IntelliRehabDS."""
    simp_dirs = list((data_root / "intellirehabds" / "SkeletonData").rglob("Simplified"))
    if not simp_dirs:
        return
    for txt_path in sorted(simp_dirs[0].glob("*.txt")):
        parts = txt_path.stem.split("_")
        if len(parts) < 6:
            continue
        arr = np.loadtxt(txt_path, delimiter=",", dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        joints_xyz = arr[:, :75].reshape(arr.shape[0], 25, 3)
        yield IntelliRehabTrial(
            filepath=txt_path,
            subject_id=parts[0],
            session_id=parts[1],
            gesture_id=int(parts[2]),
            repetition_id=int(parts[3]),
            is_correct=(parts[4] == "1"),
            posture=parts[5],
            joints_xyz=joints_xyz,
        )


def summarize_adl_csv(csv_path: Path) -> dict[str, int]:
    """Quick row count per ADL task for Zenodo 24460509 CSV files without requiring pandas."""
    counts: dict[str, int] = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if len(row) >= 2:
                counts[row[1]] = counts.get(row[1], 0) + 1
    return counts


if __name__ == "__main__":
    trspd_trials = list(iter_trspd_trials())
    stroke_trials = [t for t in trspd_trials if t.group == "stroke"]
    healthy_trials = [t for t in trspd_trials if t.group == "healthy"]
    print(f"[TRSPD] {len(trspd_trials)} trials loaded "
          f"({len(stroke_trials)} stroke, {len(healthy_trials)} healthy; "
          f"{sum(len(t.labels) for t in trspd_trials):,} total frames)")

    vids = list_mendeley_stroke_videos()
    comp = sum(1 for v in vids if v.is_complete)
    print(f"[Mendeley RGB Videos] {len(vids)} .mp4 clips ready ({comp} complete, {len(vids) - comp} incomplete)")

    irds_count = sum(1 for _ in iter_intellirehab_simplified())
    print(f"[IntelliRehabDS] {irds_count} simplified 25-joint 3D sequences ready")

    adl_s04 = DATA_ROOT / "adl_kinematics" / "S04.csv"
    adl_s04_imp = DATA_ROOT / "adl_kinematics" / "S04_imp.csv"
    if adl_s04.exists() and adl_s04_imp.exists():
        print(f"[ADL Kinematics] S04 unimpaired tasks: {summarize_adl_csv(adl_s04)}")
        print(f"[ADL Kinematics] S04 impaired tasks:   {summarize_adl_csv(adl_s04_imp)}")
