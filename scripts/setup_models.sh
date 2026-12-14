#!/usr/bin/env bash
set -euo pipefail

mkdir -p models/mediapipe
echo "Downloading official Google MediaPipe 3D Pose & Hand Landmarker bundles..."
curl -sL "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task" \
  -o models/mediapipe/pose_landmarker_full.task
curl -sL "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task" \
  -o models/mediapipe/hand_landmarker.task
ls -lh models/mediapipe/
