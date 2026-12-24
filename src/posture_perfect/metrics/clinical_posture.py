"""Clinical sagittal and coronal posture biomechanics metrics computed from PostureSkeleton3D."""

from __future__ import annotations

import math

import numpy as np

from posture_perfect.core.types import PostureMetrics, PostureSkeleton3D


def _signed_sagittal_angle(v_inf: np.ndarray, v_sup: np.ndarray) -> float:
    """Signed sagittal bend angle (deg) from inferior tangent -> superior tangent in (fwd, up) plane.
    Positive = posterior convexity (kyphotic/forward flexion: superior tilts anteriorly).
    Negative = anterior convexity (lordotic/backward extension: superior tilts posteriorly).
    """
    n1 = float(np.linalg.norm(v_inf))
    n2 = float(np.linalg.norm(v_sup))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    a = v_inf / n1
    b = v_sup / n2
    # In (x=fwd, y=up), rotating from (0,1) toward (+1,0) is clockwise => cross = a.x*b.y - a.y*b.x < 0
    # So anterior flexion (kyphosis) corresponds to -(a.x*b.y - a.y*b.x) > 0
    cross_cw = float(a[1] * b[0] - a[0] * b[1])
    dot = float(np.clip(a[0] * b[0] + a[1] * b[1], -1.0, 1.0))
    return math.degrees(math.atan2(cross_cw, dot))


def compute_posture_metrics(skeleton: PostureSkeleton3D) -> PostureMetrics:
    """Compute live clinical posture alignment metrics directly from our 3D spine & pelvis skeleton."""
    if not skeleton.valid or len(skeleton.vertebrae) < 25:
        return PostureMetrics(valid=False)

    verts = {v.name: v for v in skeleton.vertebrae}
    j3 = skeleton.joints_3d

    # World gravity up in OpenCV camera coords (+Y down => up = [0, -1, 0])
    world_up = np.array([0.0, -1.0, 0.0], dtype=np.float64)

    # Subject sagittal forward & coronal right vectors projected horizontally
    t6 = verts["T6"]
    subj_fwd = t6.rotation_mat[:, 2].copy()
    subj_fwd[1] = 0.0
    n_f = float(np.linalg.norm(subj_fwd))
    subj_fwd = subj_fwd / n_f if n_f > 1e-5 else np.array([0.0, 0.0, -1.0])

    subj_right = t6.rotation_mat[:, 0].copy()
    subj_right[1] = 0.0
    n_r = float(np.linalg.norm(subj_right))
    subj_right = subj_right / n_r if n_r > 1e-5 else np.array([-1.0, 0.0, 0.0])

    # Facing angle relative to camera: 0 deg = facing camera (-Z), +/-90 = side profile, 180 = facing away
    facing_angle_deg = math.degrees(math.atan2(float(subj_fwd[0]), float(-subj_fwd[2])))

    # 1. Craniovertebral Angle (CVA) & Forward Head Offset (cm)
    p_c7 = verts["C7"].position_m
    if "left_ear" in j3 and "right_ear" in j3:
        p_ear = 0.5 * (j3["left_ear"] + j3["right_ear"])
    else:
        p_ear = verts["C1"].position_m

    c7_to_ear = p_ear - p_c7
    horiz_fwd = float(np.dot(c7_to_ear, subj_fwd))
    vert_up = float(np.dot(c7_to_ear, world_up))
    cva_deg = math.degrees(math.atan2(max(vert_up, 1e-4), max(horiz_fwd, 1e-4))) if horiz_fwd > 0 else 90.0 - math.degrees(math.atan2(abs(horiz_fwd), max(vert_up, 1e-4)))
    cva_deg = float(np.clip(cva_deg, 15.0, 85.0))
    head_forward_cm = horiz_fwd * 100.0

    # 2. Thoracic Kyphosis (signed: + = kyphotic flexion, - = thoracic extension)
    t4_up = verts["T4"].rotation_mat[:, 1]
    t12_up = verts["T12"].rotation_mat[:, 1]
    t4_sag = np.array([np.dot(t4_up, subj_fwd), np.dot(t4_up, world_up)])
    t12_sag = np.array([np.dot(t12_up, subj_fwd), np.dot(t12_up, world_up)])
    thoracic_kyphosis_deg = _signed_sagittal_angle(t12_sag, t4_sag)

    # 3. Lumbar Lordosis (positive = normal inward lordotic curve, negative = lumbar flexion/rounding)
    l1_up = verts["L1"].rotation_mat[:, 1]
    s1_up = verts["S1"].rotation_mat[:, 1]
    l1_sag = np.array([np.dot(l1_up, subj_fwd), np.dot(l1_up, world_up)])
    s1_sag = np.array([np.dot(s1_up, subj_fwd), np.dot(s1_up, world_up)])
    lumbar_lordosis_deg = -_signed_sagittal_angle(s1_sag, l1_sag)

    # 4. Sagittal Vertical Axis (SVA): horizontal sagittal offset of C7 anterior to S1 (cm)
    p_s1 = verts["S1"].position_m
    sva_cm = float(np.dot(p_c7 - p_s1, subj_fwd)) * 100.0

    # 5. Lateral spine shift (C7 coronal shift relative to S1, cm)
    lateral_spine_shift_cm = float(np.dot(p_c7 - p_s1, subj_right)) * 100.0

    # 6. Pelvic tilt (deviation of pelvis superior axis from gravity in sagittal plane:
    # + = anterior pelvic tilt, - = posterior pelvic tilt)
    if "pelvis" in skeleton.bones:
        pelv_up = skeleton.bones["pelvis"].rotation_mat[:, 1]
    else:
        pelv_up = s1_up
    pelvis_tilt_deg = math.degrees(
        math.atan2(float(np.dot(pelv_up, subj_fwd)), max(float(np.dot(pelv_up, world_up)), 1e-4))
    )

    # 7. Coronal obliquities (Shoulders, Hips, Head)
    # Only flag coronal obliquity when subject isn't in pure side profile (far shoulder occluded)
    is_side_profile = 55.0 <= abs(facing_angle_deg) <= 125.0
    shoulder_obliquity_deg = None
    if "left_shoulder" in j3 and "right_shoulder" in j3:
        d = j3["left_shoulder"] - j3["right_shoulder"]
        horiz = max(float(np.hypot(d[0], d[2])), 1e-4)
        shoulder_obliquity_deg = math.degrees(math.atan2(-float(d[1]), horiz))

    hip_obliquity_deg = None
    if "left_hip" in j3 and "right_hip" in j3:
        d = j3["left_hip"] - j3["right_hip"]
        horiz = max(float(np.hypot(d[0], d[2])), 1e-4)
        hip_obliquity_deg = math.degrees(math.atan2(-float(d[1]), horiz))

    head_tilt_deg = None
    if "left_ear" in j3 and "right_ear" in j3:
        d = j3["left_ear"] - j3["right_ear"]
        horiz = max(float(np.hypot(d[0], d[2])), 1e-4)
        head_tilt_deg = math.degrees(math.atan2(-float(d[1]), horiz))

    # 8. Clinical Flags & Composite 0-100 Score
    flags: list[str] = []
    penalty = 0.0

    if cva_deg < 48.0:
        flags.append(f"Forward Head (CVA {cva_deg:.0f}° < 48°)")
        penalty += min(30.0, (48.0 - cva_deg) * 1.8)
    if thoracic_kyphosis_deg > 45.0:
        flags.append(f"Thoracic Hyperkyphosis ({thoracic_kyphosis_deg:.0f}°)")
        penalty += min(25.0, (thoracic_kyphosis_deg - 45.0) * 1.3)
    if abs(sva_cm) > 5.0:
        flags.append(f"Sagittal Shift (SVA {sva_cm:+.1f} cm)")
        penalty += min(20.0, (abs(sva_cm) - 5.0) * 2.0)
    if not is_side_profile and shoulder_obliquity_deg is not None and abs(shoulder_obliquity_deg) > 4.0:
        side = "Left" if shoulder_obliquity_deg > 0 else "Right"
        flags.append(f"{side} Shoulder Elevated ({abs(shoulder_obliquity_deg):.1f}°)")
        penalty += min(15.0, (abs(shoulder_obliquity_deg) - 4.0) * 1.5)
    if not is_side_profile and head_tilt_deg is not None and abs(head_tilt_deg) > 6.0:
        flags.append(f"Lateral Head Tilt ({head_tilt_deg:+.1f}°)")
        penalty += min(10.0, (abs(head_tilt_deg) - 6.0) * 1.0)

    posture_score = float(np.clip(100.0 - penalty, 0.0, 100.0))

    return PostureMetrics(
        valid=True,
        cva_deg=cva_deg,
        thoracic_kyphosis_deg=thoracic_kyphosis_deg,
        lumbar_lordosis_deg=lumbar_lordosis_deg,
        sva_cm=sva_cm,
        pelvic_tilt_deg=pelvis_tilt_deg,
        shoulder_obliquity_deg=shoulder_obliquity_deg,
        hip_obliquity_deg=hip_obliquity_deg,
        head_tilt_deg=head_tilt_deg,
        head_forward_cm=head_forward_cm,
        lateral_spine_shift_cm=lateral_spine_shift_cm,
        facing_angle_deg=facing_angle_deg,
        posture_score=posture_score,
        flags=flags,
    )
