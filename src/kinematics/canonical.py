"""
Canonical Upper-Body & Hand Biomechanical Representation
========================================================
Harmonizes Kinect v2 (25 joints: TRSPD, IntelliRehabDS) and MediaPipe Pose+Hand
(33 body + 42 hand world landmarks) into a unified right-handed anatomical frame:

  +X : Subject's anatomical right (when facing camera; canonicalized so +X always
       points toward the paretic hemispace after paretic-side canonicalization)
  +Y : Vertically UP (Pelvis -> SpineShoulder -> Head)
  +Z : Away from camera (leaning forward toward camera produces negative delta-Z)

Torso-centric normalization anchors scale to resting torso length
(||SpineShoulder - Pelvis||) without erasing frame-to-frame trunk lean, tilt, or rotation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CANONICAL_JOINTS: tuple[str, ...] = (
    "pelvis",                # 0
    "spine_mid",             # 1
    "spine_shoulder",        # 2
    "neck",                  # 3
    "head",                  # 4
    "paretic_shoulder",      # 5
    "paretic_elbow",         # 6
    "paretic_wrist",         # 7
    "paretic_hand",          # 8
    "paretic_thumb",         # 9
    "paretic_index",         # 10
    "non_paretic_shoulder",  # 11
    "non_paretic_elbow",     # 12
    "non_paretic_wrist",     # 13
    "non_paretic_hand",      # 14
)

JOINT_IDX: dict[str, int] = {name: i for i, name in enumerate(CANONICAL_JOINTS)}


@dataclass
class CanonicalSkeletonSequence:
    """
    Unified 15-joint upper-body & hand 3D trajectory sequence.
    coords_xyz: (T, 15, 3) float64 coordinates (+Y up, canonicalized so +X is paretic side)
    visibility: (T, 15) float64 confidence in [0, 1]
    fps: sampling rate in Hz
    paretic_side: "right" or "left" (original anatomical affected side before mirroring)
    is_torso_normalized: True once origin-shifted to pelvis and scaled by resting torso length
    resting_torso_length: resting ||spine_shoulder - pelvis|| in source units (meters)
    """

    coords_xyz: np.ndarray
    visibility: np.ndarray
    fps: float = 30.0
    paretic_side: str = "right"
    is_torso_normalized: bool = False
    resting_torso_length: float = 1.0

    @property
    def num_frames(self) -> int:
        return int(self.coords_xyz.shape[0])

    @classmethod
    def from_kinect25(
        cls,
        joints_xyz: np.ndarray,
        paretic_side: str = "right",
        fps: float = 30.0,
    ) -> "CanonicalSkeletonSequence":
        """
        Build canonical 15-joint sequence from Kinect v2 25-joint array (T, 25, 3).
        Kinect v2 indices:
          0=SpineBase, 1=SpineMid, 2=Neck, 3=Head,
          4=ShoulderLeft, 5=ElbowLeft, 6=WristLeft, 7=HandLeft,
          8=ShoulderRight, 9=ElbowRight, 10=WristRight, 11=HandRight,
          20=SpineShoulder, 21=HandTipLeft, 22=ThumbLeft, 23=HandTipRight, 24=ThumbRight
        """
        arr = np.asarray(joints_xyz, dtype=np.float64)
        if arr.ndim != 3 or arr.shape[1] != 25 or arr.shape[2] != 3:
            raise ValueError(f"Expected (T, 25, 3) Kinect v2 array, got {arr.shape}")

        T = arr.shape[0]
        out = np.zeros((T, len(CANONICAL_JOINTS), 3), dtype=np.float64)
        out[:, JOINT_IDX["pelvis"]] = arr[:, 0]
        out[:, JOINT_IDX["spine_mid"]] = arr[:, 1]
        out[:, JOINT_IDX["spine_shoulder"]] = arr[:, 20]
        out[:, JOINT_IDX["neck"]] = arr[:, 2]
        out[:, JOINT_IDX["head"]] = arr[:, 3]

        side = paretic_side.lower()
        if side == "right":
            p_map = (8, 9, 10, 11, 24, 23)
            np_map = (4, 5, 6, 7)
        elif side == "left":
            p_map = (4, 5, 6, 7, 22, 21)
            np_map = (8, 9, 10, 11)
        else:
            raise ValueError(f"paretic_side must be 'right' or 'left', got {paretic_side!r}")

        out[:, JOINT_IDX["paretic_shoulder"]] = arr[:, p_map[0]]
        out[:, JOINT_IDX["paretic_elbow"]] = arr[:, p_map[1]]
        out[:, JOINT_IDX["paretic_wrist"]] = arr[:, p_map[2]]
        out[:, JOINT_IDX["paretic_hand"]] = arr[:, p_map[3]]
        out[:, JOINT_IDX["paretic_thumb"]] = arr[:, p_map[4]]
        out[:, JOINT_IDX["paretic_index"]] = arr[:, p_map[5]]

        out[:, JOINT_IDX["non_paretic_shoulder"]] = arr[:, np_map[0]]
        out[:, JOINT_IDX["non_paretic_elbow"]] = arr[:, np_map[1]]
        out[:, JOINT_IDX["non_paretic_wrist"]] = arr[:, np_map[2]]
        out[:, JOINT_IDX["non_paretic_hand"]] = arr[:, np_map[3]]

        # Canonicalize lateral X so +X always points toward the paretic hemispace
        if side == "left":
            out[:, :, 0] *= -1.0

        vis = np.ones((T, len(CANONICAL_JOINTS)), dtype=np.float64)
        return cls(coords_xyz=out, visibility=vis, fps=fps, paretic_side=side)

    @classmethod
    def from_mediapipe(
        cls,
        pose_world_xyz: np.ndarray,
        pose_visibility: np.ndarray | None = None,
        left_hand_world_xyz: np.ndarray | None = None,
        right_hand_world_xyz: np.ndarray | None = None,
        paretic_side: str = "right",
        fps: float = 30.0,
    ) -> "CanonicalSkeletonSequence":
        """
        Build canonical 15-joint sequence from MediaPipe Pose 33 world landmarks (T, 33, 3)
        plus optional MediaPipe 21-keypoint Left/Right Hand world landmarks (T, 21, 3).

        Applies proper det=+1 180-deg rotation around Z: (X, Y, Z) = (-x_mp, -y_mp, +z_mp)
        so +X = subject's right, +Y = UP, +Z = away from camera (matching Kinect v2).
        """
        pose = np.asarray(pose_world_xyz, dtype=np.float64)
        if pose.ndim != 3 or pose.shape[1] != 33 or pose.shape[2] != 3:
            raise ValueError(f"Expected (T, 33, 3) MediaPipe pose array, got {pose.shape}")

        T = pose.shape[0]
        p_vis = (
            np.ones((T, 33), dtype=np.float64)
            if pose_visibility is None
            else np.clip(np.asarray(pose_visibility, dtype=np.float64), 0.0, 1.0)
        )

        # Proper rotation R_z(180): (-x, -y, +z)
        p_rot = pose.copy()
        p_rot[:, :, 0] *= -1.0
        p_rot[:, :, 1] *= -1.0

        pelvis = 0.5 * (p_rot[:, 23] + p_rot[:, 24])
        spine_sh = 0.5 * (p_rot[:, 11] + p_rot[:, 12])
        spine_mid = 0.5 * (pelvis + spine_sh)
        mouth_mid = 0.5 * (p_rot[:, 9] + p_rot[:, 10])
        neck = 0.7 * spine_sh + 0.3 * mouth_mid
        head = p_rot[:, 0]  # Nose / cranial anchor

        out = np.zeros((T, len(CANONICAL_JOINTS), 3), dtype=np.float64)
        vis = np.zeros((T, len(CANONICAL_JOINTS)), dtype=np.float64)

        out[:, JOINT_IDX["pelvis"]] = pelvis
        vis[:, JOINT_IDX["pelvis"]] = 0.5 * (p_vis[:, 23] + p_vis[:, 24])
        out[:, JOINT_IDX["spine_mid"]] = spine_mid
        vis[:, JOINT_IDX["spine_mid"]] = 0.5 * (vis[:, 0] + 0.5 * (p_vis[:, 11] + p_vis[:, 12]))
        out[:, JOINT_IDX["spine_shoulder"]] = spine_sh
        vis[:, JOINT_IDX["spine_shoulder"]] = 0.5 * (p_vis[:, 11] + p_vis[:, 12])
        out[:, JOINT_IDX["neck"]] = neck
        vis[:, JOINT_IDX["neck"]] = vis[:, JOINT_IDX["spine_shoulder"]]
        out[:, JOINT_IDX["head"]] = head
        vis[:, JOINT_IDX["head"]] = p_vis[:, 0]

        # MediaPipe Pose indices:
        # Left: 11=shoulder, 13=elbow, 15=wrist, 17=pinky, 19=index, 21=thumb
        # Right: 12=shoulder, 14=elbow, 16=wrist, 18=pinky, 20=index, 22=thumb
        def extract_arm(is_right: bool, hand_world: np.ndarray | None):
            sh_i, el_i, wr_i, pk_i, ix_i, th_i = (12, 14, 16, 18, 20, 22) if is_right else (11, 13, 15, 17, 19, 21)
            sh = p_rot[:, sh_i]
            el = p_rot[:, el_i]
            wr = p_rot[:, wr_i]
            palm = 0.5 * (p_rot[:, ix_i] + p_rot[:, pk_i])
            thumb = p_rot[:, th_i]
            index = p_rot[:, ix_i]

            if hand_world is not None:
                hw = np.asarray(hand_world, dtype=np.float64).copy()
                valid_h = ~np.isnan(hw[:, 0, 0]) & (np.linalg.norm(hw[:, 9] - hw[:, 0], axis=-1) > 1e-4)
                if np.any(valid_h):
                    hw[:, :, 0] *= -1.0
                    hw[:, :, 1] *= -1.0
                    # Anchor hand world wrist (node 0) onto body wrist so fine finger aperture stays attached to arm
                    offset = wr[valid_h] - hw[valid_h, 0]
                    palm[valid_h] = hw[valid_h, 9] + offset      # Middle MCP palm center
                    thumb[valid_h] = hw[valid_h, 4] + offset     # Thumb tip
                    index[valid_h] = hw[valid_h, 8] + offset     # Index tip

            arm_vis = np.stack(
                [p_vis[:, sh_i], p_vis[:, el_i], p_vis[:, wr_i], p_vis[:, ix_i], p_vis[:, th_i], p_vis[:, ix_i]],
                axis=1,
            )
            return (sh, el, wr, palm, thumb, index), arm_vis

        side = paretic_side.lower()
        if side == "right":
            p_pts, p_v = extract_arm(True, right_hand_world_xyz)
            np_pts, np_v = extract_arm(False, left_hand_world_xyz)
        elif side == "left":
            p_pts, p_v = extract_arm(False, left_hand_world_xyz)
            np_pts, np_v = extract_arm(True, right_hand_world_xyz)
        else:
            raise ValueError(f"paretic_side must be 'right' or 'left', got {paretic_side!r}")

        for k, name in enumerate(
            ("paretic_shoulder", "paretic_elbow", "paretic_wrist", "paretic_hand", "paretic_thumb", "paretic_index")
        ):
            out[:, JOINT_IDX[name]] = p_pts[k]
            vis[:, JOINT_IDX[name]] = p_v[:, k]

        for k, name in enumerate(
            ("non_paretic_shoulder", "non_paretic_elbow", "non_paretic_wrist", "non_paretic_hand")
        ):
            out[:, JOINT_IDX[name]] = np_pts[k]
            vis[:, JOINT_IDX[name]] = np_v[:, k]

        if side == "left":
            out[:, :, 0] *= -1.0

        return cls(coords_xyz=out, visibility=vis, fps=fps, paretic_side=side)

    def normalize_to_torso_frame(self, baseline_frames: int = 10) -> "CanonicalSkeletonSequence":
        """
        Seated-rehab-safe normalization:
        Anchors origin to the RESTING pelvis (median of initial baseline_frames) rather than
        frame-by-frame pelvis—so under-table hip/pelvis occlusion jitter never corrupts upper-body
        trajectories, AND real forward/lateral trunk translation in space is preserved!
        Scales coordinates by resting torso length (||resting_spine_shoulder - resting_pelvis||).
        """
        if self.is_torso_normalized:
            return self

        n_base = min(max(1, baseline_frames), self.num_frames)
        rest_pelvis = np.median(self.coords_xyz[:n_base, JOINT_IDX["pelvis"]], axis=0)
        centered = self.coords_xyz - rest_pelvis.reshape(1, 1, 3)

        torso_vecs = self.coords_xyz[:n_base, JOINT_IDX["spine_shoulder"]] - self.coords_xyz[:n_base, JOINT_IDX["pelvis"]]
        torso_lengths = np.linalg.norm(torso_vecs, axis=-1)
        valid_len = torso_lengths[np.isfinite(torso_lengths) & (torso_lengths > 1e-3)]
        # Fallback to inter-shoulder width * 1.45 if hips/pelvis are completely occluded under a table
        if len(valid_len) > 0:
            scale = float(np.median(valid_len))
        else:
            sh_widths = np.linalg.norm(
                self.coords_xyz[:n_base, JOINT_IDX["paretic_shoulder"]]
                - self.coords_xyz[:n_base, JOINT_IDX["non_paretic_shoulder"]],
                axis=-1,
            )
            valid_sh = sh_widths[np.isfinite(sh_widths) & (sh_widths > 1e-3)]
            scale = float(np.median(valid_sh) * 1.45) if len(valid_sh) > 0 else 1.0

        normalized = centered / scale
        return CanonicalSkeletonSequence(
            coords_xyz=normalized,
            visibility=self.visibility.copy(),
            fps=self.fps,
            paretic_side=self.paretic_side,
            is_torso_normalized=True,
            resting_torso_length=scale,
        )
