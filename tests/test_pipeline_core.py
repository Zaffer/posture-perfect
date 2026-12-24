from __future__ import annotations

import numpy as np

from posture_perfect.core.registry import list_plugins
from posture_perfect.core.types import CameraIntrinsics, RawEstimate
from posture_perfect.filters.one_euro import OneEuroPoseFilter
from posture_perfect.metrics.clinical_posture import compute_posture_metrics
from posture_perfect.solvers.spine_spline_solver import SpineSplineSolver


def _synthetic_standing_estimate(forward_head_m: float = 0.0) -> tuple[RawEstimate, CameraIntrinsics]:
    intr = CameraIntrinsics.from_fov(1280, 720, hfov_deg=78.0)
    # Standing person facing camera (-Z is anterior forward, +Y is down, -X is anatomical right)
    z = 2.0
    joints_3d = {
        "left_hip": np.array([0.12, 0.25, z]),
        "right_hip": np.array([-0.12, 0.25, z]),
        "left_shoulder": np.array([0.20, -0.25, z]),
        "right_shoulder": np.array([-0.20, -0.25, z]),
        "left_ear": np.array([0.08, -0.44, z - forward_head_m]),
        "right_ear": np.array([-0.08, -0.44, z - forward_head_m]),
        "nose": np.array([0.0, -0.43, z - 0.10 - forward_head_m]),
        "left_elbow": np.array([0.25, 0.02, z]),
        "right_elbow": np.array([-0.25, 0.02, z]),
        "left_wrist": np.array([0.26, 0.28, z - 0.05]),
        "right_wrist": np.array([-0.26, 0.28, z - 0.05]),
        "left_knee": np.array([0.12, 0.68, z]),
        "right_knee": np.array([-0.12, 0.68, z]),
        "left_ankle": np.array([0.12, 1.08, z]),
        "right_ankle": np.array([-0.12, 1.08, z]),
    }
    joints_2d = {k: intr.project(v) for k, v in joints_3d.items()}
    confs = {k: 0.95 for k in joints_3d}
    est = RawEstimate(
        estimator_name="synthetic",
        detected=True,
        joints_3d=joints_3d,
        joints_2d=joints_2d,
        confidences=confs,
        is_camera_space=True,
    )
    return est, intr


def test_registry_discovers_all_stages() -> None:
    plugins = list_plugins()
    assert "webcam" in plugins["sources"]
    assert "video_file" in plugins["sources"]
    assert {"mediapipe", "rtmw3d", "spinepose", "fusion"}.issubset(set(plugins["estimators"]))
    assert {"one_euro", "noop"}.issubset(set(plugins["filters"]))
    assert "spine_spline" in plugins["solvers"]
    assert {"web_live_3d", "opencv_ar", "headless_dump"}.issubset(set(plugins["viewers"]))


def test_intrinsics_projection_and_alignment() -> None:
    est, intr = _synthetic_standing_estimate()
    # Convert to root-relative by shifting away from camera space and verify solver recovers depth
    rel_est = RawEstimate(
        estimator_name="synthetic_rel",
        detected=True,
        joints_3d={k: v - np.array([0.0, 0.25, 2.0]) for k, v in est.joints_3d.items()},
        joints_2d=est.joints_2d,
        confidences=est.confidences,
        is_camera_space=False,
    )
    solver = SpineSplineSolver(user_height_m=1.75)
    skel = solver.solve(rel_est, intr)
    assert skel.valid
    assert len(skel.vertebrae) == 25  # S1 + 5 lumbar + 12 thoracic + 7 cervical
    assert len(skel.rib_curves_3d) == 24  # 12 left + 12 right ribs
    assert abs(skel.joints_3d["left_shoulder"][2] - 2.0) < 0.05


def test_forward_head_posture_reduces_cva_and_flags() -> None:
    solver = SpineSplineSolver()
    est_neutral, intr = _synthetic_standing_estimate(forward_head_m=0.0)
    est_fhp, _ = _synthetic_standing_estimate(forward_head_m=0.14)

    m_neutral = compute_posture_metrics(solver.solve(est_neutral, intr))
    m_fhp = compute_posture_metrics(solver.solve(est_fhp, intr))

    assert m_neutral.valid and m_fhp.valid
    assert m_neutral.cva_deg is not None and m_fhp.cva_deg is not None
    assert m_fhp.cva_deg < m_neutral.cva_deg - 15.0
    assert any("Forward Head" in f for f in m_fhp.flags)


def test_desk_sitting_upper_body_fallback() -> None:
    est, intr = _synthetic_standing_estimate()
    # Drop hips & lower body (simulating sitting at a desk)
    for k in ("left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"):
        est.joints_3d.pop(k, None)
        est.joints_2d.pop(k, None)
    skel = SpineSplineSolver().solve(est, intr)
    assert skel.valid
    assert len(skel.vertebrae) == 25
    assert "pelvis" in skel.bones


def test_one_euro_filter_reduces_high_freq_jitter() -> None:
    flt = OneEuroPoseFilter(min_cutoff_3d=1.0, beta_3d=0.5)
    rng = np.random.default_rng(42)
    raw_zs, filt_zs = [], []
    for i in range(40):
        noise = rng.normal(0.0, 0.02, size=3)
        est = RawEstimate(
            estimator_name="noisy",
            detected=True,
            joints_3d={"nose": np.array([0.0, 0.0, 1.5]) + noise},
            joints_2d={"nose": np.array([640.0, 360.0])},
            confidences={"nose": 0.9},
        )
        out = flt.apply(est, timestamp_s=i / 30.0)
        raw_zs.append(est.joints_3d["nose"][2])
        filt_zs.append(out.joints_3d["nose"][2])
    assert np.std(filt_zs[10:]) < np.std(raw_zs[10:]) * 0.65


def test_portrait_rotation_preserves_focal_length_and_swaps_dims() -> None:
    from posture_perfect.sources.base import apply_rotation_and_intrinsics

    landscape = np.zeros((720, 1280, 3), dtype=np.uint8)
    rot0, intr0 = apply_rotation_and_intrinsics(landscape, rotate_deg=0, hfov_deg=78.0)
    rot90, intr90 = apply_rotation_and_intrinsics(landscape, rotate_deg=90, hfov_deg=78.0)
    rot270, intr270 = apply_rotation_and_intrinsics(landscape, rotate_deg=270, hfov_deg=78.0)

    assert rot0.shape == (720, 1280, 3)
    assert rot90.shape == (1280, 720, 3)
    assert rot270.shape == (1280, 720, 3)
    assert intr90.width == 720 and intr90.height == 1280
    assert abs(intr90.fx - intr0.fx) < 1e-6
    assert abs(intr270.fx - intr0.fx) < 1e-6
    assert intr90.cx == 360.0 and intr90.cy == 640.0


def test_explicit_spine_keypoints_drive_actual_spinal_curvature() -> None:
    est, intr = _synthetic_standing_estimate()
    # Add a clear 80px lateral bend at mid-thoracic spine_2d keypoints
    mid_u = 640.0
    est.spine_2d = {
        "00_hip_s1": np.array([mid_u, 450.0]),
        "01_spine_01": np.array([mid_u + 15.0, 415.0]),
        "02_spine_02": np.array([mid_u + 45.0, 380.0]),
        "03_spine_03": np.array([mid_u + 75.0, 345.0]),
        "04_spine_04": np.array([mid_u + 80.0, 310.0]),
        "05_spine_05": np.array([mid_u + 50.0, 275.0]),
        "06_neck_c7": np.array([mid_u + 15.0, 245.0]),
    }
    skel = SpineSplineSolver().solve(est, intr)
    assert skel.valid
    t6_u = float(intr.project(skel.vertebrae[12].position_m)[0])
    # T6 should track the measured +80px lateral curve rather than staying straight at 640
    assert t6_u > mid_u + 55.0
