"""MediaPipe Pose Landmarker (33 3D worldLandmarks) estimator plugin."""

from __future__ import annotations

import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from posture_perfect.core.registry import register_estimator
from posture_perfect.core.types import Frame, RawEstimate
from posture_perfect.estimators.base import PoseEstimator

_MODEL_URLS = {
    "lite": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "full": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "heavy": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
}

# MediaPipe 33-landmark indices -> canonical Posture Perfect joint names
_MP_MAP: dict[int, str] = {
    0: "nose",
    2: "left_eye",
    5: "right_eye",
    7: "left_ear",
    8: "right_ear",
    11: "left_shoulder",
    12: "right_shoulder",
    13: "left_elbow",
    14: "right_elbow",
    15: "left_wrist",
    16: "right_wrist",
    23: "left_hip",
    24: "right_hip",
    25: "left_knee",
    26: "right_knee",
    27: "left_ankle",
    28: "right_ankle",
    29: "left_heel",
    30: "right_heel",
    31: "left_foot_index",
    32: "right_foot_index",
}


def _ensure_model(variant: str, weights_dir: Path) -> Path:
    if variant not in _MODEL_URLS:
        raise ValueError(f"Unknown MediaPipe variant '{variant}'. Choose from: {list(_MODEL_URLS)}")
    weights_dir.mkdir(parents=True, exist_ok=True)
    target = weights_dir / f"pose_landmarker_{variant}.task"
    if not target.exists():
        urllib.request.urlretrieve(_MODEL_URLS[variant], target)
    return target


@register_estimator("mediapipe")
class MediaPipePoseEstimator(PoseEstimator):
    """Fast 30-60+ FPS baseline estimator using Google MediaPipe Pose Landmarker."""

    def __init__(
        self,
        variant: str = "heavy",
        weights_dir: str = "weights/mediapipe",
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        self._mp = mp
        self.variant = variant
        model_path = _ensure_model(variant, Path(weights_dir))

        base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
        options = mp_vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=min_detection_confidence,
            min_pose_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = mp_vision.PoseLandmarker.create_from_options(options)
        self._last_ts_ms = -1

    def estimate(self, frame: Frame) -> RawEstimate:
        t0 = time.perf_counter()
        rgb = cv2.cvtColor(frame.image_bgr, cv2.COLOR_BGR2RGB)
        mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)

        ts_ms = int(frame.timestamp_s * 1000.0)
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms

        result = self._landmarker.detect_for_video(mp_img, ts_ms)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        if not result.pose_landmarks or not result.pose_world_landmarks:
            return RawEstimate(estimator_name=f"mediapipe:{self.variant}", detected=False, inference_ms=dt_ms)

        lms_2d = result.pose_landmarks[0]
        lms_3d = result.pose_world_landmarks[0]
        w, h = frame.intrinsics.width, frame.intrinsics.height

        joints_2d: dict[str, np.ndarray] = {}
        joints_3d: dict[str, np.ndarray] = {}
        confs: dict[str, float] = {}

        for idx, name in _MP_MAP.items():
            p2 = lms_2d[idx]
            p3 = lms_3d[idx]
            joints_2d[name] = np.array([p2.x * w, p2.y * h], dtype=np.float64)
            # MediaPipe worldLandmarks are in meters: +X right, +Y down, +Z away from camera
            joints_3d[name] = np.array([p3.x, p3.y, p3.z], dtype=np.float64)
            vis = float(getattr(p2, "visibility", 1.0) or 1.0)
            pres = float(getattr(p2, "presence", 1.0) or 1.0)
            confs[name] = float(np.clip(min(vis, pres), 0.0, 1.0))

        return RawEstimate(
            estimator_name=f"mediapipe:{self.variant}",
            detected=True,
            joints_3d=joints_3d,
            joints_2d=joints_2d,
            confidences=confs,
            is_camera_space=False,
            inference_ms=dt_ms,
        )

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
