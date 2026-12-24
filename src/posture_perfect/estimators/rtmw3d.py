"""RTMW3D (133 Whole-Body 3D Keypoints) via rtmlib + ONNX Runtime CUDA GPU."""

from __future__ import annotations

import time

import numpy as np

from posture_perfect.core.anatomy import REF_SHOULDER_WIDTH_M, REF_TORSO_LEN_M
from posture_perfect.core.gpu import ensure_onnx_cuda_preloaded
from posture_perfect.core.registry import register_estimator
from posture_perfect.core.types import Frame, RawEstimate
from posture_perfect.estimators.base import PoseEstimator

# COCO-WholeBody 133 keypoint indices -> canonical Posture Perfect joints
_COCO133_MAP: dict[int, str] = {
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
    17: "left_foot_index",
    19: "left_heel",
    20: "right_foot_index",
    22: "right_heel",
}


@register_estimator("rtmw3d")
class RTMW3DEstimator(PoseEstimator):
    """High-accuracy 133-keypoint whole-body 3D pose estimator (OpenMMLab RTMW3D via rtmlib ONNX)."""

    def __init__(
        self,
        backend: str = "onnxruntime",
        device: str = "cuda",
        mode: str = "balanced",
        user_height_m: float = 1.75,
    ) -> None:
        if device == "cuda":
            ensure_onnx_cuda_preloaded()
        from rtmlib import Wholebody3d

        self.device = device
        self.backend = backend
        self.height_scale = user_height_m / 1.75
        self._model = Wholebody3d(backend=backend, device=device, mode=mode)

    def estimate(self, frame: Frame) -> RawEstimate:
        t0 = time.perf_counter()
        outputs = self._model(frame.image_bgr)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        # rtmlib Wholebody3d returns:
        #   out[0]: (N, 133, 3) -> [u_simcc, v_simcc, z_rel_meters]
        #   out[1]: (N, 133)    -> keypoint confidence scores
        #   out[2]: (N, 133, 3) -> raw simcc indices
        #   out[3]: (N, 133, 2) -> exact full-image 2D pixel coordinates (u, v)
        if not outputs or len(outputs) < 4:
            return RawEstimate(estimator_name="rtmw3d", detected=False, inference_ms=dt_ms)

        kpts_rel, scores, _kpts_simcc, kpts_2d = outputs
        if kpts_rel is None or len(kpts_rel) == 0:
            return RawEstimate(estimator_name="rtmw3d", detected=False, inference_ms=dt_ms)

        best_idx = int(np.argmax(np.mean(scores, axis=1)))
        rel_all = np.asarray(kpts_rel[best_idx], dtype=np.float64)
        p2_all = np.asarray(kpts_2d[best_idx], dtype=np.float64)
        sc_all = np.asarray(scores[best_idx], dtype=np.float64)

        intr = frame.intrinsics
        # Estimate metric root depth Z0 using yaw-invariant vertical torso height (mid-shoulder -> mid-hip)
        # when hips are visible, falling back to shoulder span only for desk/upper-body framing.
        hips_ok = (
            sc_all[11] > 0.35
            and sc_all[12] > 0.35
            and p2_all[11, 1] < intr.height * 1.05
            and p2_all[12, 1] < intr.height * 1.05
        )
        if sc_all[5] > 0.25 and sc_all[6] > 0.25 and hips_ok:
            mid_sh_2d = 0.5 * (p2_all[5] + p2_all[6])
            mid_hip_2d = 0.5 * (p2_all[11] + p2_all[12])
            torso_px = max(float(np.linalg.norm(mid_sh_2d - mid_hip_2d)), 50.0)
            z_torso_rel = 0.25 * float(rel_all[5, 2] + rel_all[6, 2] + rel_all[11, 2] + rel_all[12, 2])
            z_torso_cam = (REF_TORSO_LEN_M * self.height_scale * intr.fy) / torso_px
            z_torso_cam = float(np.clip(z_torso_cam, 0.55, 6.0))
            z_root = z_torso_cam - z_torso_rel
        elif sc_all[5] > 0.25 and sc_all[6] > 0.25:
            sh_px = max(float(np.linalg.norm(p2_all[5] - p2_all[6])), 35.0)
            z_sh_rel = 0.5 * (float(rel_all[5, 2]) + float(rel_all[6, 2]))
            z_sh_cam = (REF_SHOULDER_WIDTH_M * self.height_scale * intr.fx) / sh_px
            z_sh_cam = float(np.clip(z_sh_cam, 0.45, 6.0))
            z_root = z_sh_cam - z_sh_rel
        else:
            z_root = 1.8

        joints_3d: dict[str, np.ndarray] = {}
        joints_2d: dict[str, np.ndarray] = {}
        confs: dict[str, float] = {}

        for idx, name in _COCO133_MAP.items():
            if idx >= len(p2_all):
                continue
            u = float(p2_all[idx, 0])
            v = float(p2_all[idx, 1])
            z_cam = float(np.clip(z_root + float(rel_all[idx, 2]), 0.35, 8.0))
            x_cam = (u - intr.cx) * z_cam / intr.fx
            y_cam = (v - intr.cy) * z_cam / intr.fy
            joints_3d[name] = np.array([x_cam, y_cam, z_cam], dtype=np.float64)
            joints_2d[name] = np.array([u, v], dtype=np.float64)
            confs[name] = float(np.clip(sc_all[idx], 0.0, 1.0))

        return RawEstimate(
            estimator_name="rtmw3d",
            detected=True,
            joints_3d=joints_3d,
            joints_2d=joints_2d,
            confidences=confs,
            is_camera_space=True,
            inference_ms=dt_ms,
            metadata={"num_wholebody_kpts": int(len(p2_all)), "z_root_m": round(z_root, 3)},
        )
