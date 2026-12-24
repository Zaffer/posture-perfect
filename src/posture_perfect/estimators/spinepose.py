"""DFKI SpinePose 2.1 (SpineTrack-37 + optional 3D camera-space lifting) estimator plugin."""

from __future__ import annotations

import time

import numpy as np

from posture_perfect.core.gpu import ensure_onnx_cuda_preloaded
from posture_perfect.core.registry import register_estimator
from posture_perfect.core.types import Frame, RawEstimate
from posture_perfect.estimators.base import PoseEstimator

# SpineTrack-37 indices -> canonical Posture Perfect joints
_SPINETRACK_BODY_MAP: dict[int, str] = {
    0: "nose",
    1: "left_eye",
    2: "right_eye",
    3: "left_ear",
    4: "right_ear",
    5: "left_shoulder",
    6: "right_shoulder",
    7: "left_elbow",
    8: "right_elbow",
    9: "left_wrist",
    10: "right_wrist",
    11: "left_hip",
    12: "right_hip",
    13: "left_knee",
    14: "right_knee",
    15: "left_ankle",
    16: "right_ankle",
    20: "left_foot_index",
    21: "right_foot_index",
    24: "left_heel",
    25: "right_heel",
}

# Ordered inferior -> superior vertebral chain in SpineTrack-37
_ORDERED_SPINE_CHAIN: tuple[tuple[int, str], ...] = (
    (19, "00_hip_s1"),
    (26, "01_spine_01"),
    (27, "02_spine_02"),
    (28, "03_spine_03"),
    (29, "04_spine_04"),
    (30, "05_spine_05"),
    (18, "06_neck_c7"),
    (35, "07_neck_02"),
    (36, "08_neck_03"),
)


@register_estimator("spinepose")
class SpinePoseEstimator(PoseEstimator):
    """Explicit spine-tracking estimator using DFKI SpinePose 2.1 (SpineTrack-37 + 3D lifting)."""

    def __init__(
        self,
        mode: str = "large",
        detector: str = "rfdetr",
        enable_lifting: bool = True,
        camera_field_of_view: float = 78.0,
        primary_subject_height: float = 1.75,
        device: str = "cuda",
        backend: str = "onnxruntime",
    ) -> None:
        if device == "cuda":
            ensure_onnx_cuda_preloaded()
        from spinepose import SpinePoseEstimator as _DFKISpinePose

        self.mode = mode
        self.enable_lifting = enable_lifting
        self._estimator = _DFKISpinePose(
            mode=mode,
            detector=detector,
            enable_lifting=enable_lifting,
            camera_field_of_view=camera_field_of_view,
            estimate_metric_scale=True,
            primary_subject_height=primary_subject_height,
            device=device,
            backend=backend,
        )

    def estimate(self, frame: Frame) -> RawEstimate:
        t0 = time.perf_counter()
        bboxes = self._estimator.detect(frame.image_bgr)
        if bboxes is None or len(bboxes) == 0:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return RawEstimate(estimator_name=f"spinepose:{self.mode}", detected=False, inference_ms=dt_ms)

        # Feed exact rotated frame intrinsics to SpinePose's 3D lifter when available
        lifter = getattr(self._estimator, "_lifting_model", None)
        if lifter is not None:
            intr = frame.intrinsics
            lifter.camera_intrinsics = np.array(
                [[intr.fx, 0.0, intr.cx], [0.0, intr.fy, intr.cy], [0.0, 0.0, 1.0]],
                dtype=np.float32,
            )

        out = self._estimator.estimate(frame.image_bgr, bboxes)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        kpts_3d = None
        if len(out) == 3:
            kpts_2d, scores, kpts_3d = out
        else:
            kpts_2d, scores = out

        kpts_2d = np.asarray(kpts_2d, dtype=np.float64)
        scores = np.asarray(scores, dtype=np.float64)
        if kpts_2d.ndim == 2:
            kpts_2d = kpts_2d[None, ...]
            scores = scores[None, ...]
        if len(kpts_2d) == 0:
            return RawEstimate(estimator_name=f"spinepose:{self.mode}", detected=False, inference_ms=dt_ms)

        best_idx = int(np.argmax(np.mean(scores, axis=1)))
        pts2 = kpts_2d[best_idx]
        scs = scores[best_idx]
        pts3 = None
        if kpts_3d is not None and len(kpts_3d) > best_idx:
            arr3 = np.asarray(kpts_3d[best_idx], dtype=np.float64)
            if arr3.shape[-1] == 3 and np.isfinite(arr3).all() and float(np.linalg.norm(arr3)) > 1e-4:
                pts3 = arr3

        joints_2d: dict[str, np.ndarray] = {}
        joints_3d: dict[str, np.ndarray] = {}
        confs: dict[str, float] = {}

        for idx, name in _SPINETRACK_BODY_MAP.items():
            if idx < len(pts2):
                joints_2d[name] = pts2[idx, :2].copy()
                confs[name] = float(np.clip(scs[idx], 0.0, 1.0))
                if pts3 is not None and idx < len(pts3):
                    joints_3d[name] = pts3[idx, :3].copy()

        spine_2d: dict[str, np.ndarray] = {}
        spine_3d: dict[str, np.ndarray] = {}
        w, h = frame.intrinsics.width, frame.intrinsics.height
        for idx, label in _ORDERED_SPINE_CHAIN:
            if idx < len(pts2) and scs[idx] > 0.30:
                u, v = float(pts2[idx, 0]), float(pts2[idx, 1])
                # Only keep spinal keypoints genuinely inside the visible camera frame
                if -20.0 <= u <= w + 20.0 and -20.0 <= v <= h + 20.0:
                    spine_2d[label] = pts2[idx, :2].copy()
                    if pts3 is not None and idx < len(pts3):
                        spine_3d[label] = pts3[idx, :3].copy()

        # SpinePose 3D lifter requires mostly full-body visibility; if hips are off-frame
        # (desk framing), prefer clean 2D-unprojected spine rather than hallucinated 3D hips.
        hips_in_frame = (
            "left_hip" in joints_2d
            and "right_hip" in joints_2d
            and confs.get("left_hip", 0.0) > 0.35
            and confs.get("right_hip", 0.0) > 0.35
            and joints_2d["left_hip"][1] < h * 1.05
            and joints_2d["right_hip"][1] < h * 1.05
        )
        if not hips_in_frame:
            joints_3d = {}
            spine_3d = {}

        # Check whether 3D coordinates are already in camera space (mean Z > 0.4 m)
        is_cam = False
        if joints_3d:
            mean_z = float(np.mean([v[2] for v in joints_3d.values()]))
            is_cam = mean_z > 0.4

        return RawEstimate(
            estimator_name=f"spinepose:{self.mode}" + ("+3d" if pts3 is not None else "+2d"),
            detected=True,
            joints_3d=joints_3d,
            joints_2d=joints_2d,
            confidences=confs,
            spine_2d=spine_2d,
            spine_3d=spine_3d,
            is_camera_space=is_cam,
            inference_ms=dt_ms,
            metadata={
                "total_kpts": int(len(pts2)),
                "spine_kpts_2d": len(spine_2d),
                "spine_kpts_3d": len(spine_3d),
                "has_lifting_3d": pts3 is not None,
            },
        )

    def close(self) -> None:
        if hasattr(self._estimator, "close"):
            self._estimator.close()
