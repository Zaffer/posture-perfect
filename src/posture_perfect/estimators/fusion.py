"""Composable multi-estimator fusion: combines a primary 3D body tracker with a dedicated spine tracker."""

from __future__ import annotations

from typing import Any

from posture_perfect.core.registry import create_estimator, register_estimator
from posture_perfect.core.types import Frame, RawEstimate
from posture_perfect.estimators.base import PoseEstimator


@register_estimator("fusion")
class FusionEstimator(PoseEstimator):
    """Fuses 3D body joints from `body_estimator` (e.g. rtmw3d or mediapipe) with
    explicit vertebral chain landmarks from `spine_estimator` (e.g. spinepose)."""

    def __init__(
        self,
        body_estimator: str = "rtmw3d",
        body_kwargs: dict[str, Any] | None = None,
        spine_estimator: str = "spinepose",
        spine_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.body = create_estimator(body_estimator, **(body_kwargs or {}))
        self.spine = create_estimator(spine_estimator, **(spine_kwargs or {}))
        self._label = f"fusion({body_estimator}+{spine_estimator})"

    def estimate(self, frame: Frame) -> RawEstimate:
        body_est = self.body.estimate(frame)
        spine_est = self.spine.estimate(frame)

        if not body_est.detected and not spine_est.detected:
            return RawEstimate(
                estimator_name=self._label,
                detected=False,
                inference_ms=body_est.inference_ms + spine_est.inference_ms,
            )

        if not body_est.detected:
            spine_est.estimator_name = self._label
            return spine_est

        # Merge explicit spine measurements into the rich 3D body estimate
        merged = RawEstimate(
            estimator_name=self._label,
            detected=True,
            joints_3d=dict(body_est.joints_3d),
            joints_2d=dict(body_est.joints_2d),
            confidences=dict(body_est.confidences),
            spine_2d=dict(spine_est.spine_2d) if spine_est.detected else dict(body_est.spine_2d),
            spine_3d=dict(spine_est.spine_3d) if (spine_est.detected and spine_est.spine_3d) else dict(body_est.spine_3d),
            anatomical_markers_3d=dict(body_est.anatomical_markers_3d),
            is_camera_space=body_est.is_camera_space,
            inference_ms=body_est.inference_ms + spine_est.inference_ms,
            metadata={
                "body_ms": round(body_est.inference_ms, 2),
                "spine_ms": round(spine_est.inference_ms, 2),
                "spine_kpts": len(spine_est.spine_2d) if spine_est.detected else 0,
                "markers_3d": len(body_est.anatomical_markers_3d),
            },
        )
        return merged

    def close(self) -> None:
        self.body.close()
        self.spine.close()


@register_estimator("fusion_nlf")
class FusionNLFEstimator(FusionEstimator):
    """Best-of-breed hybrid: NLF metric 3D optical-mocap body/pelvis/ribcage + SpinePose 9-point spine."""

    def __init__(self) -> None:
        super().__init__(
            body_estimator="nlf",
            body_kwargs={"device": "cuda", "num_aug": 1},
            spine_estimator="spinepose",
            spine_kwargs={"mode": "large", "enable_lifting": False, "device": "cuda"},
        )
        self._label = "fusion_nlf(nlf+spinepose)"
