"""
Signal Conditioning & Noise Suppression for Markerless Rehabilitation Kinematics
================================================================================
1. Confidence gating & short dropout (<150 ms) cubic/linear spline interpolation
   with explicit valid_mask output so prolonged occlusions are flagged, not hallucinated.
2. Causal 1-Euro adaptive low-pass filter for zero-lag real-time patient feedback.
3. Zero-phase 4th-order Butterworth low-pass filter (fc = 6.0 Hz) for clinical
   velocity, acceleration, jerk, SPARC, and NMU smoothness biomarkers.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import butter, filtfilt

from .canonical import CanonicalSkeletonSequence


def interpolate_short_dropouts(
    coords_xyz: np.ndarray,
    visibility: np.ndarray,
    fps: float = 30.0,
    min_visibility: float = 0.5,
    max_gap_ms: float = 150.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Repair brief keypoint dropouts (<= max_gap_ms) via cubic/linear interpolation.
    Longer occlusion runs remain marked False in valid_mask (T, J) so downstream
    angle calculators can exclude unreliable segments safely.
    """
    coords = np.array(coords_xyz, dtype=np.float64, copy=True)
    vis = np.asarray(visibility, dtype=np.float64)
    T, J, _ = coords.shape
    max_gap_frames = max(1, int(round((max_gap_ms / 1000.0) * fps)))

    finite_mask = np.all(np.isfinite(coords), axis=-1)
    raw_valid = finite_mask & (vis >= min_visibility)
    repaired_valid = raw_valid.copy()

    t_idx = np.arange(T, dtype=np.float64)
    for j in range(J):
        good = np.where(raw_valid[:, j])[0]
        if len(good) == T:
            continue
        if len(good) == 0:
            # Fallback to any finite observation regardless of visibility so filtfilt never spreads NaN
            any_fin = np.where(finite_mask[:, j])[0]
            if len(any_fin) >= 2:
                for axis in range(3):
                    fn = interp1d(
                        t_idx[any_fin],
                        coords[any_fin, j, axis],
                        kind="linear",
                        bounds_error=False,
                        fill_value=(coords[any_fin[0], j, axis], coords[any_fin[-1], j, axis]),
                    )
                    missing = ~finite_mask[:, j]
                    coords[missing, j, axis] = fn(t_idx[missing])
            elif len(any_fin) == 1:
                coords[:, j, :] = coords[any_fin[0], j, :]
            else:
                coords[:, j, :] = 0.0
            continue
        if len(good) == 1:
            coords[:, j, :] = coords[good[0], j, :]
            continue

        kind = "cubic" if len(good) >= 4 else "linear"
        for axis in range(3):
            fn = interp1d(
                t_idx[good],
                coords[good, j, axis],
                kind=kind,
                bounds_error=False,
                fill_value=(coords[good[0], j, axis], coords[good[-1], j, axis]),
            )
            missing = ~raw_valid[:, j]
            coords[missing, j, axis] = fn(t_idx[missing])

        # Mark short interior gaps (<= max_gap_frames) as valid after interpolation
        for k in range(len(good) - 1):
            gap = good[k + 1] - good[k] - 1
            if 0 < gap <= max_gap_frames:
                repaired_valid[good[k] + 1 : good[k + 1], j] = True

    return coords, repaired_valid


class OneEuroFilter:
    """
    Adaptive causal 1-Euro Filter (Casiez et al., CHI 2012) for real-time pose overlays.
    Suppresses jitter when stationary while minimizing lag during rapid reaching.
    """

    def __init__(self, fps: float = 30.0, min_cutoff: float = 1.5, beta: float = 2.0, d_cutoff: float = 1.0) -> None:
        self.fps = max(float(fps), 1.0)
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: np.ndarray | None = None
        self._dx_prev: np.ndarray | None = None

    @staticmethod
    def _alpha(dt: float, cutoff: np.ndarray | float) -> np.ndarray | float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = None

    def filter_frame(self, x: np.ndarray, dt: float | None = None) -> np.ndarray:
        step = (1.0 / self.fps) if dt is None or dt <= 0 else float(dt)
        val = np.asarray(x, dtype=np.float64)
        if self._x_prev is None:
            self._x_prev = val.copy()
            self._dx_prev = np.zeros_like(val)
            return val.copy()

        dx = (val - self._x_prev) / step
        a_d = self._alpha(step, self.d_cutoff)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = self._alpha(step, cutoff)
        x_hat = a * val + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat

    def filter_sequence(self, seq: np.ndarray) -> np.ndarray:
        self.reset()
        arr = np.asarray(seq, dtype=np.float64)
        out = np.empty_like(arr)
        for i in range(arr.shape[0]):
            out[i] = self.filter_frame(arr[i])
        return out


def butterworth_zero_phase(
    coords_xyz: np.ndarray,
    fps: float = 30.0,
    cutoff_hz: float = 6.0,
    order: int = 4,
) -> np.ndarray:
    """
    Zero-phase 4th-order Butterworth low-pass filter along time axis 0.
    Standard biomechanics cutoff (6 Hz) removes monocular keypoint jitter without
    attenuating physiological human upper-limb movement frequencies (0.5 - 4 Hz).
    """
    arr = np.asarray(coords_xyz, dtype=np.float64)
    T = arr.shape[0]
    if T < 9:
        return arr.copy()

    nyq = 0.5 * max(float(fps), 2.0 * cutoff_hz + 1.0)
    wn = min(max(cutoff_hz / nyq, 0.01), 0.95)
    b, a = butter(order, wn, btype="low", analog=False)
    padlen = min(3 * max(len(a), len(b)), T - 2)
    return filtfilt(b, a, arr, axis=0, padlen=padlen)


def condition_skeleton_sequence(
    seq: CanonicalSkeletonSequence,
    cutoff_hz: float = 6.0,
    min_visibility: float = 0.5,
    max_gap_ms: float = 150.0,
    normalize_torso: bool = True,
) -> tuple[CanonicalSkeletonSequence, np.ndarray]:
    """
    End-to-end Stage 1 conditioning:
      1) Interpolate short keypoint dropouts (<150 ms) & produce valid_mask (T, 15)
      2) Apply zero-phase 6 Hz Butterworth low-pass filter
      3) Optionally normalize to torso-length units
    """
    interp_xyz, valid_mask = interpolate_short_dropouts(
        seq.coords_xyz,
        seq.visibility,
        fps=seq.fps,
        min_visibility=min_visibility,
        max_gap_ms=max_gap_ms,
    )
    smooth_xyz = butterworth_zero_phase(interp_xyz, fps=seq.fps, cutoff_hz=cutoff_hz)
    conditioned = CanonicalSkeletonSequence(
        coords_xyz=smooth_xyz,
        visibility=np.where(valid_mask, np.maximum(seq.visibility, min_visibility), seq.visibility),
        fps=seq.fps,
        paretic_side=seq.paretic_side,
        is_torso_normalized=seq.is_torso_normalized,
        resting_torso_length=seq.resting_torso_length,
    )
    if normalize_torso and not conditioned.is_torso_normalized:
        conditioned = conditioned.normalize_to_torso_frame()
    return conditioned, valid_mask
