"""Posture-focused 3D biomechanical skeleton solver with 24 coupled vertebrae, ribs, scapulae & pelvis."""

from __future__ import annotations

import time

import numpy as np
from scipy.interpolate import CubicSpline

from posture_perfect.core.anatomy import (
    AXIAL_TWIST_WEIGHTS,
    LIMB_BONE_SPECS,
    NEUTRAL_SAGITTAL_OFFSET_M,
    REF_HEIGHT_M,
    REF_HIP_WIDTH_M,
    REF_SHOULDER_WIDTH_M,
    REF_TORSO_LEN_M,
    VERTEBRA_ARC_FRACTIONS,
    VERTEBRA_LEVELS,
    VERTEBRA_RADII_M,
    vertebra_region,
)
from posture_perfect.core.registry import register_solver
from posture_perfect.core.types import (
    BonePose,
    CameraIntrinsics,
    PostureSkeleton3D,
    RawEstimate,
)
from posture_perfect.solvers.base import SkeletonSolver


def _unit(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-6 or not np.isfinite(n):
        return fallback.copy()
    return v / n


def _orthonormal_frame(
    right_hint: np.ndarray, up_vec: np.ndarray, forward_hint: np.ndarray | None = None
) -> np.ndarray:
    """Build 3x3 right-handed basis [col0=right, col1=superior_up, col2=anterior_forward].

    Note: In OpenCV camera space (+X right, +Y down, +Z away from camera),
    a subject facing the camera has:
      subject anatomical right ~ -X (viewer left)
      subject superior up      ~ -Y
      subject anterior forward ~ -Z (toward camera)
    """
    up = _unit(up_vec, np.array([0.0, -1.0, 0.0]))
    if forward_hint is not None:
        fwd = forward_hint - np.dot(forward_hint, up) * up
        fwd = _unit(fwd, np.array([0.0, 0.0, -1.0]))
        # right = up x fwd (right-handed: cross(right, up) = fwd)
        right = _unit(np.cross(up, fwd), right_hint)
        fwd = _unit(np.cross(right, up), fwd)
    else:
        right = right_hint - np.dot(right_hint, up) * up
        right = _unit(right, np.array([-1.0, 0.0, 0.0]))
        fwd = _unit(np.cross(right, up), np.array([0.0, 0.0, -1.0]))
        right = _unit(np.cross(up, fwd), right)
    return np.column_stack([right, up, fwd])


def _align_root_relative_to_camera(
    joints_3d: dict[str, np.ndarray],
    joints_2d: dict[str, np.ndarray],
    confidences: dict[str, float],
    intrinsics: CameraIntrinsics,
    min_conf: float = 0.25,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Closed-form weighted linear least squares solving 3D translation t=(tx,ty,tz)
    so camera-space points (P_rel + t) project onto observed 2D pixels (u, v)."""
    rows_a = []
    rows_b = []

    priority_joints = {
        "left_shoulder": 2.5,
        "right_shoulder": 2.5,
        "left_hip": 2.0,
        "right_hip": 2.0,
        "nose": 1.8,
        "left_ear": 1.4,
        "right_ear": 1.4,
        "left_elbow": 1.2,
        "right_elbow": 1.2,
        "left_knee": 1.0,
        "right_knee": 1.0,
    }

    fx, fy, cx, cy = intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy
    for name, p3 in joints_3d.items():
        if name not in joints_2d:
            continue
        c = confidences.get(name, 0.5)
        if c < min_conf:
            continue
        u, v = float(joints_2d[name][0]), float(joints_2d[name][1])
        # Skip points clearly outside the visible image frame
        if u < -40 or u > intrinsics.width + 40 or v < -40 or v > intrinsics.height + 40:
            continue
        w = np.sqrt(c * priority_joints.get(name, 0.7))
        du = u - cx
        dv = v - cy
        x, y, z = float(p3[0]), float(p3[1]), float(p3[2])

        # fx*(x + tx) - du*(z + tz) = 0  =>  fx*tx - du*tz = du*z - fx*x
        rows_a.append([w * fx, 0.0, -w * du])
        rows_b.append(w * (du * z - fx * x))
        # fy*(y + ty) - dv*(z + tz) = 0  =>  fy*ty - dv*tz = dv*z - fy*y
        rows_a.append([0.0, w * fy, -w * dv])
        rows_b.append(w * (dv * z - fy * y))

    if len(rows_a) < 4:
        t = np.array([0.0, 0.0, 1.5], dtype=np.float64)
    else:
        A = np.asarray(rows_a, dtype=np.float64)
        b = np.asarray(rows_b, dtype=np.float64)
        t, *_ = np.linalg.lstsq(A, b, rcond=None)
        # Clamp unrealistic depth explosions
        t[2] = float(np.clip(t[2], 0.45, 8.0))

    aligned = {k: np.asarray(v, dtype=np.float64) + t for k, v in joints_3d.items()}
    return aligned, t


def _limb_bone(
    name: str, p0: np.ndarray, p1: np.ndarray, radius_m: float, region: str, conf: float
) -> BonePose:
    vec = p1 - p0
    length = float(np.linalg.norm(vec))
    up = _unit(vec, np.array([0.0, 1.0, 0.0]))
    ref = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.8 else np.array([0.0, 0.0, 1.0])
    rot = _orthonormal_frame(ref, up)
    return BonePose(
        name=name,
        region=region,
        position_m=p0.copy(),
        end_position_m=p1.copy(),
        rotation_mat=rot,
        length_m=length,
        radius_m=radius_m,
        confidence=conf,
    )


@register_solver("spine_spline")
class SpineSplineSolver(SkeletonSolver):
    """Reconstructs a posture-focused 3D anatomical skeleton:
    - 25 oriented spinal segments (S1, L5-L1, T12-T1, C7-C1) via C² cubic spline + Panjabi weights
    - 12 pairs of anatomical ribs + sternum anchored to T1-T12
    - Pelvis iliac ring, clavicles, posterior scapulae, cranium, and major limb bones
    """

    def __init__(
        self,
        user_height_m: float = 1.75,
        neutral_curve_blend: float = 0.85,
        min_joint_conf: float = 0.25,
    ) -> None:
        self.user_height_m = user_height_m
        self.height_scale = user_height_m / REF_HEIGHT_M
        self.neutral_curve_blend = neutral_curve_blend
        self.min_joint_conf = min_joint_conf

    def _lift_2d_only_to_3d(
        self, estimate: RawEstimate, intrinsics: CameraIntrinsics
    ) -> dict[str, np.ndarray]:
        """Fallback for 2D-only estimators (e.g., 2D SpinePose): unproject onto an anthropometric depth plane."""
        j2 = estimate.joints_2d
        if "left_shoulder" in j2 and "right_shoulder" in j2:
            sh_px = float(np.linalg.norm(j2["left_shoulder"] - j2["right_shoulder"]))
            sh_px = max(sh_px, 40.0)
            z_est = (REF_SHOULDER_WIDTH_M * self.height_scale * intrinsics.fx) / sh_px
            z_est = float(np.clip(z_est, 0.5, 5.0))
        else:
            z_est = 1.4

        out: dict[str, np.ndarray] = {}
        for k, uv in j2.items():
            x = (float(uv[0]) - intrinsics.cx) * z_est / intrinsics.fx
            y = (float(uv[1]) - intrinsics.cy) * z_est / intrinsics.fy
            out[k] = np.array([x, y, z_est], dtype=np.float64)
        return out

    def solve(self, estimate: RawEstimate, intrinsics: CameraIntrinsics) -> PostureSkeleton3D:
        t0 = time.perf_counter()
        if not estimate.detected:
            return PostureSkeleton3D(valid=False, solver_name="spine_spline", camera_intrinsics=intrinsics)

        confs = estimate.confidences

        # 1. Obtain camera-space 3D joints (in meters)
        if estimate.joints_3d:
            if estimate.is_camera_space:
                j3 = {k: np.asarray(v, dtype=np.float64).copy() for k, v in estimate.joints_3d.items()}
                cam_shift = np.zeros(3)
            else:
                j3, cam_shift = _align_root_relative_to_camera(
                    estimate.joints_3d, estimate.joints_2d, confs, intrinsics, self.min_joint_conf
                )
        elif estimate.joints_2d:
            j3 = self._lift_2d_only_to_3d(estimate, intrinsics)
            cam_shift = np.zeros(3)
        else:
            return PostureSkeleton3D(valid=False, solver_name="spine_spline", camera_intrinsics=intrinsics)

        if "left_shoulder" not in j3 or "right_shoulder" not in j3:
            return PostureSkeleton3D(valid=False, solver_name="spine_spline", camera_intrinsics=intrinsics)

        ls = j3["left_shoulder"]
        rs = j3["right_shoulder"]
        mid_shoulder = 0.5 * (ls + rs)
        shoulder_width = float(np.linalg.norm(ls - rs))

        # 2. Pelvis anchor (use observed hips if visible & reliable; else infer seated desk pelvis)
        lh = j3.get("left_hip")
        rh = j3.get("right_hip")
        hips_visible = (
            lh is not None
            and rh is not None
            and confs.get("left_hip", 0.0) >= 0.35
            and confs.get("right_hip", 0.0) >= 0.35
        )
        if hips_visible and "left_hip" in estimate.joints_2d and "right_hip" in estimate.joints_2d:
            # Also check hips are actually inside or close to the image vertically
            h_lim = intrinsics.height * 1.18
            if (
                estimate.joints_2d["left_hip"][1] > h_lim
                and estimate.joints_2d["right_hip"][1] > h_lim
            ):
                hips_visible = False

        if hips_visible:
            assert lh is not None and rh is not None
            mid_hip = 0.5 * (lh + rh)
            pelvis_right_hint = rh - lh
            hip_width = max(float(np.linalg.norm(rh - lh)), 0.16 * self.height_scale)
        else:
            torso_len = REF_TORSO_LEN_M * self.height_scale
            # In OpenCV camera space, +Y is gravity down
            mid_hip = mid_shoulder + np.array([0.0, torso_len, 0.0])
            pelvis_right_hint = rs - ls
            hip_width = REF_HIP_WIDTH_M * self.height_scale
            rh_syn = mid_hip + 0.5 * hip_width * _unit(rs - ls, np.array([-1.0, 0.0, 0.0]))
            lh_syn = mid_hip - 0.5 * hip_width * _unit(rs - ls, np.array([-1.0, 0.0, 0.0]))
            lh, rh = lh_syn, rh_syn

        # 3. Head / Cranium & Ear / Nose anchors
        le = j3.get("left_ear")
        re = j3.get("right_ear")
        nose = j3.get("nose")
        if le is not None and re is not None:
            mid_ear = 0.5 * (le + re)
            head_right_hint = re - le
        elif nose is not None:
            mid_ear = nose + np.array([0.0, 0.02, 0.08 * self.height_scale])
            head_right_hint = rs - ls
        else:
            mid_ear = mid_shoulder + np.array([0.0, -0.22 * self.height_scale, 0.0])
            head_right_hint = rs - ls

        # Anatomical anterior (forward) vector estimate
        trunk_up = _unit(mid_shoulder - mid_hip, np.array([0.0, -1.0, 0.0]))
        shoulder_right = _unit(rs - ls, np.array([-1.0, 0.0, 0.0]))
        # Cross(right, up) = anterior forward direction in OpenCV coords!
        # Verify: facing camera => right=(-1,0,0), up=(0,-1,0) => cross(right,up)=(0,0,1)? Wait:
        # (-1,0,0) x (0,-1,0) = (0, 0, +1) which points AWAY from camera!
        # Therefore anatomical anterior = cross(up, right)!
        # Verify: (0,-1,0) x (-1,0,0) = (0, 0, -1) => TOWARD camera! Correct!
        thorax_fwd = _unit(np.cross(trunk_up, shoulder_right), np.array([0.0, 0.0, -1.0]))
        # Refine with nose if available (ensures sign consistency even in extreme side views)
        if nose is not None:
            head_fwd_obs = nose - mid_ear
            if float(np.linalg.norm(head_fwd_obs)) > 0.02:
                head_fwd = _unit(head_fwd_obs, thorax_fwd)
                # Keep thorax forward consistent in general hemisphere when shoulders are ambiguous
                if float(np.dot(thorax_fwd, head_fwd)) < -0.5 and shoulder_width < 0.12:
                    thorax_fwd = -thorax_fwd
            else:
                head_fwd = thorax_fwd
        else:
            head_fwd = thorax_fwd

        pelvis_up = trunk_up
        pelvis_right = _unit(pelvis_right_hint, shoulder_right)
        pelvis_fwd = _unit(np.cross(pelvis_up, pelvis_right), thorax_fwd)

        # Build canonical frames [col0=right, col1=up, col2=anterior_fwd]
        R_pelvis = np.column_stack([
            _unit(np.cross(pelvis_fwd, pelvis_up), pelvis_right),
            pelvis_up,
            pelvis_fwd,
        ])
        R_thorax = np.column_stack([
            _unit(np.cross(thorax_fwd, trunk_up), shoulder_right),
            trunk_up,
            thorax_fwd,
        ])
        head_up = _unit(mid_ear - mid_shoulder, trunk_up)
        R_head = np.column_stack([
            _unit(np.cross(head_fwd, head_up), head_right_hint),
            head_up,
            head_fwd,
        ])

        # 4. Reconstruct all 25 spinal levels (S1 -> L5..L1 -> T12..T1 -> C7..C1)
        # S1 sits slightly posterior to mid-hip center; C7 sits slightly posterior to mid-shoulder;
        # C1 (atlas) sits slightly inferior to mid-ear (base of occiput).
        p_s1 = mid_hip - 0.035 * self.height_scale * pelvis_fwd
        p_c7 = mid_shoulder - 0.030 * self.height_scale * thorax_fwd + 0.025 * self.height_scale * trunk_up
        p_c1 = mid_ear - 0.035 * self.height_scale * head_up - 0.015 * self.height_scale * head_fwd

        # Check if explicit spine keypoints exist (e.g., from SpinePose / SIMSPINE!)
        explicit_spine_pts = self._extract_explicit_spine_3d(estimate, cam_shift, intrinsics, p_s1, p_c7, p_c1)

        if explicit_spine_pts is not None and len(explicit_spine_pts) >= 4:
            # Fit C² smoothing cubic spline directly through measured spinal knots!
            t_knots, xyz_knots = explicit_spine_pts
            cs_x = CubicSpline(t_knots, xyz_knots[:, 0], bc_type="natural")
            cs_y = CubicSpline(t_knots, xyz_knots[:, 1], bc_type="natural")
            cs_z = CubicSpline(t_knots, xyz_knots[:, 2], bc_type="natural")
            vert_centers = np.column_stack([
                cs_x(VERTEBRA_ARC_FRACTIONS),
                cs_y(VERTEBRA_ARC_FRACTIONS),
                cs_z(VERTEBRA_ARC_FRACTIONS),
            ])
            # Add gentle physiological sagittal S-curve prior (smaller blend when explicit spine measured)
            s_blend = 0.25 * self.neutral_curve_blend
            for i in range(len(VERTEBRA_LEVELS)):
                vert_centers[i] += (NEUTRAL_SAGITTAL_OFFSET_M[i] * self.height_scale * s_blend) * thorax_fwd
        else:
            # 3-anchor Hermite/Cubic spline (S1 -> mid-thorax -> C7 -> C1) + physiological S-curve
            p_l3 = p_s1 + 0.22 * (p_c7 - p_s1) + 0.024 * self.height_scale * self.neutral_curve_blend * pelvis_fwd
            p_t6 = p_s1 + 0.62 * (p_c7 - p_s1) - 0.044 * self.height_scale * self.neutral_curve_blend * thorax_fwd
            t_knots = np.array([0.0, 0.184, 0.597, 0.802, 1.0], dtype=np.float64)
            xyz_knots = np.vstack([p_s1, p_l3, p_t6, p_c7, p_c1])
            cs_x = CubicSpline(t_knots, xyz_knots[:, 0], bc_type="natural")
            cs_y = CubicSpline(t_knots, xyz_knots[:, 1], bc_type="natural")
            cs_z = CubicSpline(t_knots, xyz_knots[:, 2], bc_type="natural")
            vert_centers = np.column_stack([
                cs_x(VERTEBRA_ARC_FRACTIONS),
                cs_y(VERTEBRA_ARC_FRACTIONS),
                cs_z(VERTEBRA_ARC_FRACTIONS),
            ])

        # Compute per-vertebra orientation matrices using spline tangent + Panjabi axial twist weighting
        vertebrae: list[BonePose] = []
        n_v = len(VERTEBRA_LEVELS)
        cum_twist = np.cumsum(AXIAL_TWIST_WEIGHTS)
        cum_twist /= max(cum_twist[-1], 1e-6)
        # Forward vector smoothly transitions from pelvis_fwd -> thorax_fwd -> head_fwd
        spine_conf = float(np.mean([confs.get("left_shoulder", 0.7), confs.get("right_shoulder", 0.7)]))

        for i, lvl in enumerate(VERTEBRA_LEVELS):
            if i == 0:
                tang = vert_centers[1] - vert_centers[0]
            elif i == n_v - 1:
                tang = vert_centers[-1] - vert_centers[-2]
            else:
                tang = vert_centers[i + 1] - vert_centers[i - 1]
            v_up = _unit(tang, trunk_up)

            frac = VERTEBRA_ARC_FRACTIONS[i]
            if frac <= 0.78:
                alpha = frac / 0.78
                fwd_interp = _unit((1.0 - alpha) * pelvis_fwd + alpha * thorax_fwd, thorax_fwd)
            else:
                alpha = (frac - 0.78) / 0.22
                # Weight cervical twist heavier toward C1-C2 (atlantoaxial)
                tw = float(cum_twist[i] - cum_twist[18]) / max(float(cum_twist[-1] - cum_twist[18]), 1e-6)
                fwd_interp = _unit((1.0 - tw) * thorax_fwd + tw * head_fwd, head_fwd)

            v_fwd = _unit(fwd_interp - np.dot(fwd_interp, v_up) * v_up, thorax_fwd)
            v_right = _unit(np.cross(v_fwd, v_up), shoulder_right)
            v_rot = np.column_stack([v_right, v_up, v_fwd])

            seg_len = (
                float(np.linalg.norm(vert_centers[min(i + 1, n_v - 1)] - vert_centers[max(i - 1, 0)]))
                * (0.5 if 0 < i < n_v - 1 else 1.0)
            )
            vertebrae.append(
                BonePose(
                    name=lvl,
                    region=vertebra_region(lvl),
                    position_m=vert_centers[i].copy(),
                    rotation_mat=v_rot,
                    length_m=max(seg_len, 0.014),
                    radius_m=float(VERTEBRA_RADII_M[i] * self.height_scale),
                    confidence=spine_conf,
                )
            )

        # 5. Thoracic Rib Cage (12 rib pairs anchored to T12..T1 -> indices 6..17) & Sternum
        rib_curves_3d: list[np.ndarray] = []
        t1_pos = vertebrae[17].position_m
        t10_pos = vertebrae[8].position_m
        sternum_top = t1_pos + 0.125 * self.height_scale * thorax_fwd - 0.03 * self.height_scale * trunk_up
        sternum_bot = t10_pos + 0.145 * self.height_scale * thorax_fwd + 0.03 * self.height_scale * trunk_up

        # Rib cage lateral half-widths and AP depths for T12 (idx 6) up to T1 (idx 17)
        # Order: idx 6=T12, 7=T11, ..., 17=T1 (rib_num = 18 - idx => 12 down to 1)
        rib_width_profile = {
            1: 0.085, 2: 0.105, 3: 0.122, 4: 0.135, 5: 0.144, 6: 0.150,
            7: 0.152, 8: 0.148, 9: 0.140, 10: 0.130, 11: 0.116, 12: 0.100,
        }
        rib_depth_profile = {
            1: 0.068, 2: 0.082, 3: 0.095, 4: 0.105, 5: 0.112, 6: 0.116,
            7: 0.116, 8: 0.112, 9: 0.105, 10: 0.096, 11: 0.082, 12: 0.068,
        }
        chest_scale = np.clip(shoulder_width / max(REF_SHOULDER_WIDTH_M, 0.1), 0.75, 1.30)

        for idx in range(6, 18):
            rib_num = 18 - idx  # 12..1
            v = vertebrae[idx]
            rx = rib_width_profile[rib_num] * chest_scale
            rz = rib_depth_profile[rib_num] * chest_scale
            # Floating ribs (11, 12) wrap only ~55-68% around laterally; true/false ribs (1-10) wrap to sternum
            max_theta = np.pi * (0.55 if rib_num == 12 else (0.68 if rib_num == 11 else 0.96))
            thetas = np.linspace(0.0, max_theta, 9)
            v_r = v.rotation_mat[:, 0]
            v_u = v.rotation_mat[:, 1]
            v_f = v.rotation_mat[:, 2]

            for side in (-1.0, 1.0):
                pts = []
                for th in thetas:
                    # Slight natural downward slope anteriorly (ribs slope down ~15 deg)
                    lat = side * rx * np.sin(th)
                    ant = rz * (1.0 - np.cos(th)) * 0.68
                    drop = -0.022 * self.height_scale * (th / np.pi)
                    pts.append(v.position_m + lat * v_r + ant * v_f + drop * v_u)
                rib_curves_3d.append(np.asarray(pts, dtype=np.float64))

        # 6. Major anatomical bones dictionary
        bones: dict[str, BonePose] = {}
        bones["sternum"] = _limb_bone("sternum", sternum_top, sternum_bot, 0.018 * self.height_scale, "ribcage", spine_conf)
        bones["left_clavicle"] = _limb_bone(
            "left_clavicle", sternum_top, ls, 0.009 * self.height_scale, "shoulder", confs.get("left_shoulder", 0.7)
        )
        bones["right_clavicle"] = _limb_bone(
            "right_clavicle", sternum_top, rs, 0.009 * self.height_scale, "shoulder", confs.get("right_shoulder", 0.7)
        )
        bones["skull"] = BonePose(
            name="skull",
            region="head",
            position_m=mid_ear + 0.03 * self.height_scale * head_up,
            end_position_m=mid_ear + 0.13 * self.height_scale * head_up,
            rotation_mat=R_head,
            length_m=0.18 * self.height_scale,
            radius_m=0.085 * self.height_scale,
            confidence=confs.get("nose", 0.7),
        )
        bones["pelvis"] = BonePose(
            name="pelvis",
            region="pelvis",
            position_m=mid_hip.copy(),
            rotation_mat=R_pelvis,
            length_m=hip_width,
            radius_m=0.07 * self.height_scale,
            confidence=confs.get("left_hip", 0.5) if hips_visible else 0.3,
        )

        # Posterior triangular Scapulae riding on posterior thoracic cage (T2-T7 levels)
        t2_p = vertebrae[16].position_m
        t7_p = vertebrae[11].position_m
        t_r = R_thorax[:, 0]
        t_f = R_thorax[:, 2]
        scapula_polys: dict[str, np.ndarray] = {
            "left_scapula": np.vstack([
                ls - 0.025 * self.height_scale * t_f,  # acromion
                t2_p - 0.055 * chest_scale * t_r - 0.028 * self.height_scale * t_f,  # superior medial angle
                t7_p - 0.068 * chest_scale * t_r - 0.022 * self.height_scale * t_f,  # inferior angle
            ]),
            "right_scapula": np.vstack([
                rs - 0.025 * self.height_scale * t_f,
                t2_p + 0.055 * chest_scale * t_r - 0.028 * self.height_scale * t_f,
                t7_p + 0.068 * chest_scale * t_r - 0.022 * self.height_scale * t_f,
            ]),
        }

        # Pelvis ring outline (closed polyline of iliac crests, ASIS, symphysis, PSIS, sacrum)
        pr = R_pelvis[:, 0]
        pu = R_pelvis[:, 1]
        pf = R_pelvis[:, 2]
        hw = hip_width * 0.62
        pelvis_ring = np.vstack([
            p_s1,
            mid_hip + hw * 0.82 * pr + 0.065 * self.height_scale * pu - 0.03 * self.height_scale * pf,
            mid_hip + hw * 1.05 * pr + 0.035 * self.height_scale * pu + 0.055 * self.height_scale * pf,
            mid_hip + hw * 0.55 * pr - 0.055 * self.height_scale * pu + 0.055 * self.height_scale * pf,
            mid_hip - 0.065 * self.height_scale * pu + 0.065 * self.height_scale * pf,
            mid_hip - hw * 0.55 * pr - 0.055 * self.height_scale * pu + 0.055 * self.height_scale * pf,
            mid_hip - hw * 1.05 * pr + 0.035 * self.height_scale * pu + 0.055 * self.height_scale * pf,
            mid_hip - hw * 0.82 * pr + 0.065 * self.height_scale * pu - 0.03 * self.height_scale * pf,
            p_s1,
        ])

        # Limb bones
        for bone_name, j0, j1, rad, region in LIMB_BONE_SPECS:
            if j0 in j3 and j1 in j3:
                c0 = confs.get(j0, 0.5)
                c1 = confs.get(j1, 0.5)
                if min(c0, c1) >= self.min_joint_conf:
                    bones[bone_name] = _limb_bone(
                        bone_name, j3[j0], j3[j1], rad * self.height_scale, region, min(c0, c1)
                    )

        # Project canonical joints cleanly back into 2D for AR overlay consistency
        joints_2d_proj = {k: intrinsics.project(v) for k, v in j3.items()}

        return PostureSkeleton3D(
            valid=True,
            solver_name="spine_spline",
            vertebrae=vertebrae,
            bones=bones,
            rib_curves_3d=rib_curves_3d,
            scapula_polys_3d=scapula_polys,
            pelvis_ring_3d=pelvis_ring,
            joints_3d=j3,
            joints_2d=joints_2d_proj,
            confidences=dict(confs),
            camera_intrinsics=intrinsics,
            scale_m_per_unit=self.height_scale,
            solve_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def _extract_explicit_spine_3d(
        self,
        estimate: RawEstimate,
        cam_shift: np.ndarray,
        intrinsics: CameraIntrinsics,
        p_s1: np.ndarray,
        p_c7: np.ndarray,
        p_c1: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """If the estimator supplied explicit spinal landmarks (e.g., SpinePose 9 spine points),
        map them into camera-space 3D knots along [0.0..1.0]."""
        if estimate.spine_3d and len(estimate.spine_3d) >= 4:
            items = sorted(estimate.spine_3d.items(), key=lambda kv: kv[0])
            pts = np.asarray([v + (0.0 if estimate.is_camera_space else cam_shift) for _, v in items], dtype=np.float64)
            # Verify monotonic bottom-to-top vertical ordering in camera Y (+Y down -> Y should decrease)
            if float(pts[0, 1]) > float(pts[-1, 1]) + 0.08:
                t = np.linspace(0.0, 0.90, len(pts))
                return np.concatenate([t, [1.0]]), np.vstack([pts, p_c1])

        if estimate.spine_2d and len(estimate.spine_2d) >= 4:
            # Map known SpineTrack labels to approximate anatomical arc fractions along S1(0) -> C1(1)
            label_frac = {
                "00_hip_s1": 0.00,
                "01_spine_01": 0.14,
                "02_spine_02": 0.28,
                "03_spine_03": 0.42,
                "04_spine_04": 0.56,
                "05_spine_05": 0.70,
                "06_neck_c7": 0.80,
                "07_neck_02": 0.88,
                "08_neck_03": 0.95,
            }
            ordered = sorted(estimate.spine_2d.items(), key=lambda kv: kv[0])
            ts_list, pts_3d = [], []
            for label, uv in ordered:
                frac = label_frac.get(label)
                if frac is None:
                    continue
                alpha = min(frac / 0.802, 1.0)
                z_interp = float((1.0 - alpha) * p_s1[2] + alpha * p_c7[2])
                x = (float(uv[0]) - intrinsics.cx) * z_interp / intrinsics.fx
                y = (float(uv[1]) - intrinsics.cy) * z_interp / intrinsics.fy
                ts_list.append(frac)
                pts_3d.append(np.array([x, y, z_interp], dtype=np.float64))
            if len(ts_list) >= 3:
                # Anchor bottom with p_s1 if hips were off-frame (e.g. desk sitting)
                if ts_list[0] > 0.05:
                    ts_list.insert(0, 0.0)
                    pts_3d.insert(0, p_s1)
                if ts_list[-1] < 0.98:
                    ts_list.append(1.0)
                    pts_3d.append(p_c1)
                return np.asarray(ts_list, dtype=np.float64), np.vstack(pts_3d)

        return None
