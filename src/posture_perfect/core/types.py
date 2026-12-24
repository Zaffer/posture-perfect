from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(slots=True)
class CameraIntrinsics:
    """Pinhole camera intrinsics in OpenCV camera coordinates (+X right, +Y down, +Z forward)."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_fov(cls, width: int, height: int, hfov_deg: float = 78.0) -> CameraIntrinsics:
        """Approximate intrinsics from horizontal field-of-view (Logitech BRIO default ~78 deg)."""
        hfov_rad = np.deg2rad(hfov_deg)
        fx = (width * 0.5) / np.tan(hfov_rad * 0.5)
        fy = fx
        return cls(
            width=width,
            height=height,
            fx=float(fx),
            fy=float(fy),
            cx=width * 0.5,
            cy=height * 0.5,
        )

    def project(self, pts_3d: np.ndarray) -> np.ndarray:
        """Project (..., 3) camera-space points (meters) to (..., 2) pixel coordinates."""
        pts = np.asarray(pts_3d, dtype=np.float64)
        z = np.maximum(pts[..., 2], 1e-4)
        u = self.fx * (pts[..., 0] / z) + self.cx
        v = self.fy * (pts[..., 1] / z) + self.cy
        return np.stack([u, v], axis=-1)

    def unproject_ray(self, uv: np.ndarray) -> np.ndarray:
        """Return unit direction rays for (..., 2) pixel coordinates."""
        pts = np.asarray(uv, dtype=np.float64)
        x = (pts[..., 0] - self.cx) / self.fx
        y = (pts[..., 1] - self.cy) / self.fy
        rays = np.stack([x, y, np.ones_like(x)], axis=-1)
        norms = np.linalg.norm(rays, axis=-1, keepdims=True)
        return rays / np.maximum(norms, 1e-8)

    def to_dict(self) -> dict[str, float | int]:
        return {
            "width": self.width,
            "height": self.height,
            "fx": self.fx,
            "fy": self.fy,
            "cx": self.cx,
            "cy": self.cy,
        }


@dataclass(slots=True)
class Frame:
    """Single video frame with timestamp and camera intrinsics."""

    image_bgr: np.ndarray
    timestamp_s: float
    frame_idx: int
    intrinsics: CameraIntrinsics


@dataclass(slots=True)
class RawEstimate:
    """Standardized output contract from any swappable PoseEstimator plugin.

    Coordinate convention (OpenCV camera space):
      +X: viewer right (subject anatomical left when facing camera)
      +Y: downward (gravity aligned when camera is level)
      +Z: depth away from camera (meters)

    Note: Some estimators (e.g., MediaPipe worldLandmarks, RTMW3D) output root-relative
    3D coordinates; `is_camera_space=False` signals the SkeletonSolver to align the 3D
    skeleton into metric camera space using 2D projections and camera intrinsics.
    """

    estimator_name: str
    detected: bool = False
    joints_3d: dict[str, np.ndarray] = field(default_factory=dict)
    joints_2d: dict[str, np.ndarray] = field(default_factory=dict)
    confidences: dict[str, float] = field(default_factory=dict)
    # Optional explicit vertebral chain landmarks (e.g., from SpinePose / SIMSPINE / NLF)
    spine_2d: dict[str, np.ndarray] = field(default_factory=dict)
    spine_3d: dict[str, np.ndarray] = field(default_factory=dict)
    # Optional dense optical-mocap anatomical markers (e.g., NLF bml_movi_87: lasis, lpsis, sternum, backneck, scapulae)
    anatomical_markers_3d: dict[str, np.ndarray] = field(default_factory=dict)
    # Optional subsampled 3D body surface vertices (N, 3) in meters for translucent skin visualization
    body_surface_3d: np.ndarray | None = None
    is_camera_space: bool = False
    inference_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class BonePose:
    """Single 3D anatomical bone / vertebral segment in camera space (meters)."""

    name: str
    region: str  # cervical | thoracic | lumbar | sacrum | pelvis | ribcage | shoulder | head | limb
    position_m: np.ndarray  # (3,) center or proximal origin in meters
    rotation_mat: np.ndarray  # (3, 3) columns = [right, superior/up, anterior/forward]
    length_m: float
    radius_m: float
    confidence: float = 1.0
    end_position_m: np.ndarray | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "name": self.name,
            "region": self.region,
            "pos": [round(float(x), 4) for x in self.position_m],
            "rot": [[round(float(v), 4) for v in row] for row in self.rotation_mat],
            "len": round(float(self.length_m), 4),
            "rad": round(float(self.radius_m), 4),
            "conf": round(float(self.confidence), 3),
        }
        if self.end_position_m is not None:
            d["end"] = [round(float(x), 4) for x in self.end_position_m]
        return d


@dataclass(slots=True)
class PostureSkeleton3D:
    """Biomechanical posture-focused 3D anatomical skeleton ready for AR overlay & 3D orbit."""

    valid: bool = False
    solver_name: str = ""
    # Ordered bottom-to-top: S1, L5..L1, T12..T1, C7..C1 (25 vertebral bodies/sacrum)
    vertebrae: list[BonePose] = field(default_factory=list)
    # Major bones (skull, mandible, pelvis, sternum, clavicles, scapulae, humeri, radii/ulnae, femora, tibiae)
    bones: dict[str, BonePose] = field(default_factory=dict)
    # 3D polylines for anatomical rendering in camera space (meters)
    rib_curves_3d: list[np.ndarray] = field(default_factory=list)  # each (K, 3)
    scapula_polys_3d: dict[str, np.ndarray] = field(default_factory=dict)  # left/right (3, 3)
    pelvis_ring_3d: np.ndarray | None = None  # (M, 3) iliac crest & pelvic girdle outline
    body_surface_3d: np.ndarray | None = None  # optional (N, 3) translucent skin point cloud
    joints_3d: dict[str, np.ndarray] = field(default_factory=dict)
    joints_2d: dict[str, np.ndarray] = field(default_factory=dict)
    confidences: dict[str, float] = field(default_factory=dict)
    camera_intrinsics: CameraIntrinsics | None = None
    scale_m_per_unit: float = 1.0
    solve_ms: float = 0.0

    def to_wire_dict(self) -> dict[str, Any]:
        """Compact JSON-serializable payload for WebSocket / Three.js live 3D viewer."""
        return {
            "valid": self.valid,
            "solver": self.solver_name,
            "vertebrae": [v.to_dict() for v in self.vertebrae],
            "bones": {k: b.to_dict() for k, b in self.bones.items()},
            "ribs": [
                [[round(float(c), 4) for c in pt] for pt in curve]
                for curve in self.rib_curves_3d
            ],
            "scapulae": {
                k: [[round(float(c), 4) for c in pt] for pt in poly]
                for k, poly in self.scapula_polys_3d.items()
            },
            "pelvis_ring": (
                [[round(float(c), 4) for c in pt] for pt in self.pelvis_ring_3d]
                if self.pelvis_ring_3d is not None
                else None
            ),
            "body_surface": (
                [[round(float(c), 3) for c in pt] for pt in self.body_surface_3d]
                if self.body_surface_3d is not None
                else None
            ),
            "joints_3d": {
                k: [round(float(x), 4) for x in v] for k, v in self.joints_3d.items()
            },
            "joints_2d": {
                k: [round(float(x), 1) for x in v] for k, v in self.joints_2d.items()
            },
            "confidences": {k: round(float(v), 3) for k, v in self.confidences.items()},
            "intrinsics": self.camera_intrinsics.to_dict() if self.camera_intrinsics else None,
        }


@dataclass(slots=True)
class PostureMetrics:
    """Quantitative sagittal & coronal clinical posture metrics computed from PostureSkeleton3D."""

    valid: bool = False
    cva_deg: float | None = None  # Craniovertebral angle (normal > 50 deg)
    thoracic_kyphosis_deg: float | None = None  # T4-T12 sagittal angle (normal 20-40 deg)
    lumbar_lordosis_deg: float | None = None  # L1-S1 sagittal angle (normal 40-60 deg)
    sva_cm: float | None = None  # Sagittal vertical axis C7-S1 horizontal offset (normal < 4 cm)
    pelvic_tilt_deg: float | None = None  # Anterior/posterior pelvic tilt
    shoulder_obliquity_deg: float | None = None  # Left-right shoulder level difference
    hip_obliquity_deg: float | None = None  # Left-right hip level difference
    head_tilt_deg: float | None = None  # Coronal head lateral tilt
    head_forward_cm: float | None = None  # Anterior ear offset from C7/shoulder plane
    lateral_spine_shift_cm: float | None = None  # C7 coronal offset from S1
    facing_angle_deg: float | None = None  # 0=front, +/-90=side sagittal, 180=back
    posture_score: float | None = None  # 0-100 composite score
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "cva_deg": _r(self.cva_deg, 1),
            "thoracic_kyphosis_deg": _r(self.thoracic_kyphosis_deg, 1),
            "lumbar_lordosis_deg": _r(self.lumbar_lordosis_deg, 1),
            "sva_cm": _r(self.sva_cm, 1),
            "pelvic_tilt_deg": _r(self.pelvic_tilt_deg, 1),
            "shoulder_obliquity_deg": _r(self.shoulder_obliquity_deg, 1),
            "hip_obliquity_deg": _r(self.hip_obliquity_deg, 1),
            "head_tilt_deg": _r(self.head_tilt_deg, 1),
            "head_forward_cm": _r(self.head_forward_cm, 1),
            "lateral_spine_shift_cm": _r(self.lateral_spine_shift_cm, 1),
            "facing_angle_deg": _r(self.facing_angle_deg, 1),
            "posture_score": _r(self.posture_score, 0),
            "flags": self.flags,
        }


@dataclass(slots=True)
class PipelineOutput:
    """Full result of running one frame through the composable pipeline."""

    frame: Frame
    raw: RawEstimate
    filtered: RawEstimate
    skeleton: PostureSkeleton3D
    metrics: PostureMetrics
    timings_ms: dict[str, float] = field(default_factory=dict)


def _r(val: float | None, digits: int) -> float | None:
    return round(float(val), digits) if val is not None else None
