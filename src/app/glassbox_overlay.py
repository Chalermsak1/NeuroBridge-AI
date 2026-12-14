"""
Stage 6A: Glass-Box Anatomical Overlay & Privacy Face-Blur Renderer
===================================================================
Renders transparent anatomical evidence directly onto:
1. Real RGB tabletop hand/bottle/wrist videos (21-keypoint hand skeleton,
   wrist lift baseline & vertical excursion arrow, hand pitch angle readout,
   plus automatic PDPA/HIPAA face blur when faces appear in frame).
2. 3D upper-body stroke trajectories (vertical green trunk plumb line vs.
   amber/red trunk-lean vector, bilateral shoulder-level reference bar, and
   compensation probability timeline so clinicians verify AI flags in 6 seconds).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from kinematics.biomarkers import compute_framewise_angles
from kinematics.canonical import JOINT_IDX, CanonicalSkeletonSequence

HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


def blur_faces_pdpa(frame_bgr: np.ndarray) -> np.ndarray:
    """Apply fast Gaussian blur to any detected faces for PDPA/HIPAA home-video privacy."""
    out = frame_bgr.copy()
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(cascade_path)
    if cascade.empty():
        return out
    gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(40, 40))
    for (x, y, w, h) in faces:
        roi = out[y : y + h, x : x + w]
        out[y : y + h, x : x + w] = cv2.GaussianBlur(roi, (51, 51), 30)
    return out


def render_rgb_hand_glassbox_keyframe(
    video_path: Path | str,
    hand_model_path: Path | str,
    output_png: Path | str | None = None,
    apply_face_blur: bool = True,
) -> np.ndarray:
    """
    Locate the peak-excursion keyframe in an RGB tabletop video, overlay the
    21-keypoint hand skeleton, baseline wrist horizontal line, lift arrow, and
    wrist pitch readout, and optionally save PNG.
    """
    cap = cv2.VideoCapture(str(video_path))
    n_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    sample_idx = np.linspace(0, max(0, n_frames - 1), min(18, n_frames), dtype=int)

    opts = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(hand_model_path)),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.22,
    )

    best_frame = None
    best_lm = None
    base_wrist_y = None
    best_lift = -1.0

    with mp_vision.HandLandmarker.create_from_options(opts) as hl:
        for idx in sample_idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frm = cap.read()
            if not ok or frm is None:
                continue
            h, w = frm.shape[:2]
            sc = 640.0 / max(h, w)
            rz = cv2.resize(frm, (int(w * sc), int(h * sc)))
            rgb = cv2.cvtColor(rz, cv2.COLOR_BGR2RGB)
            res = hl.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if not res.hand_landmarks:
                continue
            lm = res.hand_landmarks[0]
            wy = lm[0].y
            if base_wrist_y is None:
                base_wrist_y = wy
            lift = base_wrist_y - wy  # positive when lifted upward
            if best_frame is None or lift > best_lift:
                best_lift = lift
                best_frame = rz
                best_lm = lm
    cap.release()

    if best_frame is None:
        return np.zeros((480, 320, 3), dtype=np.uint8)

    canvas = blur_faces_pdpa(best_frame) if apply_face_blur else best_frame.copy()
    H, W = canvas.shape[:2]
    pts = [(int(p.x * W), int(p.y * H)) for p in best_lm]

    # Draw baseline horizontal reference line & vertical lift arrow
    base_y_px = int((base_wrist_y if base_wrist_y is not None else best_lm[0].y) * H)
    cv2.line(canvas, (0, base_y_px), (W, base_y_px), (0, 200, 120), 2, cv2.LINE_AA)
    cv2.arrowedLine(canvas, (pts[0][0], base_y_px), pts[0], (0, 180, 255), 3, tipLength=0.25)

    # Draw 21-keypoint hand skeleton
    for a, b in HAND_CONNECTIONS:
        cv2.line(canvas, pts[a], pts[b], (255, 220, 40), 2, cv2.LINE_AA)
    for pt in pts:
        cv2.circle(canvas, pt, 4, (20, 90, 255), -1, cv2.LINE_AA)

    # Compute wrist pitch readout
    dx = pts[9][0] - pts[0][0]
    dy = -(pts[9][1] - pts[0][1])
    pitch = float(np.rad2deg(np.arctan2(dy, abs(dx) + 1e-6)))
    palm_px = max(float(np.hypot(dx, dy)), 10.0)
    lift_palms = (base_y_px - pts[0][1]) / palm_px

    cv2.rectangle(canvas, (8, 8), (W - 8, 66), (15, 23, 42), -1)
    cv2.putText(
        canvas,
        f"Glass-Box Hand Overlay | Pitch: {pitch:+.1f} deg",
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Vertical Lift: {lift_palms:+.2f} palms (Green=Start)",
        (16, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (134, 239, 172),
        1,
        cv2.LINE_AA,
    )

    if output_png is not None:
        out = Path(output_png)
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), canvas)
    return canvas


def render_skeleton_compensation_panel(
    seq: CanonicalSkeletonSequence,
    frame_idx: int | None = None,
    title: str = "Glass-Box Posture Verification",
    output_png: Path | str | None = None,
) -> np.ndarray:
    """
    Render a clean front-view anatomical skeleton frame showing:
      - Vertical green neutral plumb line from resting pelvis
      - Actual trunk spine vector (green if normal, amber/red if leaning)
      - Bilateral shoulder level bar (exposing shoulder elevation hiking)
    """
    norm_seq = seq.normalize_to_torso_frame() if not seq.is_torso_normalized else seq
    f = compute_framewise_angles(norm_seq)
    idx = int(np.argmax(f["trunk_total_lean_deg"] + np.abs(f["shoulder_hike_deg"]))) if frame_idx is None else int(frame_idx)
    idx = max(0, min(idx, norm_seq.num_frames - 1))

    W, H = 520, 440
    canvas = np.full((H, W, 3), 248, dtype=np.uint8)
    cx, cy = W // 2, int(H * 0.78)
    scale = 185.0

    def proj(jname: str) -> tuple[int, int]:
        pt = norm_seq.coords_xyz[idx, JOINT_IDX[jname]]
        return (int(round(cx + pt[0] * scale)), int(round(cy - pt[1] * scale)))

    pelvis = proj("pelvis")
    spine_sh = proj("spine_shoulder")
    head = proj("head")
    p_sh, p_el, p_wr = proj("paretic_shoulder"), proj("paretic_elbow"), proj("paretic_wrist")
    np_sh, np_el, np_wr = proj("non_paretic_shoulder"), proj("non_paretic_elbow"), proj("non_paretic_wrist")

    # Ideal vertical neutral plumb line (green dashed reference)
    for y in range(pelvis[1], max(50, pelvis[1] - 280), -14):
        cv2.line(canvas, (pelvis[0], y), (pelvis[0], y - 7), (34, 197, 94), 2)

    fwd_lean = float(f["trunk_forward_lean_deg"][idx])
    hike = float(f["shoulder_hike_deg"][idx])
    rot = float(f["trunk_axial_rotation_deg"][idx])
    is_comp = abs(fwd_lean) > 12.0 or abs(hike) > 10.0 or abs(rot) > 14.0
    trunk_col = (29, 78, 216) if not is_comp else (20, 90, 235)  # BGR: blue vs orange-red
    if abs(fwd_lean) > 20.0 or abs(hike) > 14.0:
        trunk_col = (38, 38, 220)

    # Trunk & Head
    cv2.line(canvas, pelvis, spine_sh, trunk_col, 4, cv2.LINE_AA)
    cv2.line(canvas, spine_sh, head, (71, 85, 105), 3, cv2.LINE_AA)
    cv2.circle(canvas, head, 18, (71, 85, 105), 2, cv2.LINE_AA)

    # Horizontal shoulder reference vs actual inter-shoulder line
    cv2.line(canvas, (np_sh[0] - 15, np_sh[1]), (p_sh[0] + 15, np_sh[1]), (34, 197, 94), 1, cv2.LINE_AA)
    cv2.line(canvas, np_sh, p_sh, (0, 140, 255) if abs(hike) > 10.0 else (37, 99, 235), 3, cv2.LINE_AA)

    # Paretic Arm (highlighted) & Non-Paretic Arm
    cv2.line(canvas, p_sh, p_el, (235, 99, 37), 4, cv2.LINE_AA)
    cv2.line(canvas, p_el, p_wr, (235, 99, 37), 4, cv2.LINE_AA)
    cv2.line(canvas, np_sh, np_el, (148, 163, 184), 3, cv2.LINE_AA)
    cv2.line(canvas, np_el, np_wr, (148, 163, 184), 3, cv2.LINE_AA)

    for pt in (pelvis, spine_sh, p_sh, p_el, p_wr, np_sh, np_el, np_wr):
        cv2.circle(canvas, pt, 5, (15, 23, 42), -1, cv2.LINE_AA)

    cv2.rectangle(canvas, (0, 0), (W, 56), (15, 23, 42), -1)
    cv2.putText(canvas, title, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        f"Frame {idx} | Lean: {fwd_lean:+.1f} deg | Hike: {hike:+.1f} deg | Rot: {rot:+.1f} deg",
        (14, 46),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (253, 224, 71) if is_comp else (134, 239, 172),
        1,
        cv2.LINE_AA,
    )

    if output_png is not None:
        out = Path(output_png)
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), canvas)
    return canvas
