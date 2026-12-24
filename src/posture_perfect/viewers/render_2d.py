"""Shared 2D-projected anatomical X-ray AR overlay renderer for OpenCV, headless dumps, and web stream."""

from __future__ import annotations

import cv2
import numpy as np

from posture_perfect.core.types import PipelineOutput

# BGR colors by anatomical region
_REGION_BGR = {
    "sacrum": (190, 190, 210),
    "lumbar": (248, 189, 56),     # cyan-blue
    "thoracic": (247, 85, 168),   # purple-magenta
    "cervical": (129, 185, 16),   # emerald green
    "ribcage": (210, 225, 240),   # bone ivory
    "shoulder": (110, 215, 250),  # warm gold
    "pelvis": (220, 230, 245),    # ivory
    "head": (235, 240, 248),
    "limb": (230, 235, 240),
}


def _to_px(pt: np.ndarray) -> tuple[int, int]:
    return (int(round(float(pt[0]))), int(round(float(pt[1]))))


def draw_anatomical_ar_overlay(
    output: PipelineOutput,
    show_ribs: bool = True,
    show_scapulae: bool = True,
    show_hud: bool = True,
    show_vertebra_labels: bool = False,
) -> np.ndarray:
    """Project PostureSkeleton3D directly onto the BGR video frame with translucent bone layers."""
    canvas = output.frame.image_bgr.copy()
    skel = output.skeleton
    intr = skel.camera_intrinsics or output.frame.intrinsics

    if skel.valid and intr is not None:
        overlay = canvas.copy()

        # 1. Translucent Scapulae (posterior plates)
        if show_scapulae:
            for poly_3d in skel.scapula_polys_3d.values():
                pts_2d = intr.project(poly_3d).astype(np.int32)
                cv2.fillPoly(overlay, [pts_2d], (140, 180, 210))
                cv2.polylines(overlay, [pts_2d], True, (200, 230, 255), 1, cv2.LINE_AA)

        # 2. Translucent Thoracic Rib Cage (24 ribs)
        if show_ribs and skel.rib_curves_3d:
            for curve in skel.rib_curves_3d:
                pts_2d = intr.project(curve).astype(np.int32)
                cv2.polylines(overlay, [pts_2d], False, (205, 220, 235), 2, cv2.LINE_AA)

        # 3. Pelvis Ring
        if skel.pelvis_ring_3d is not None:
            pts_2d = intr.project(skel.pelvis_ring_3d).astype(np.int32)
            cv2.polylines(overlay, [pts_2d], False, (220, 235, 250), 2, cv2.LINE_AA)

        # Blend ribcage/scapulae softly onto video so live body stays visible through X-ray
        cv2.addWeighted(overlay, 0.55, canvas, 0.45, 0.0, canvas)

        # 4. Major Bones (Clavicles, Sternum, Limbs)
        for name, bone in skel.bones.items():
            if bone.end_position_m is None or name == "skull":
                continue
            p0 = _to_px(intr.project(bone.position_m))
            p1 = _to_px(intr.project(bone.end_position_m))
            col = _REGION_BGR.get(bone.region, (230, 235, 240))
            thickness = 4 if name in ("sternum", "left_femur", "right_femur") else 3
            cv2.line(canvas, p0, p1, (20, 28, 42), thickness + 3, cv2.LINE_AA)
            cv2.line(canvas, p0, p1, col, thickness, cv2.LINE_AA)
            cv2.circle(canvas, p0, 4, (245, 248, 255), -1, cv2.LINE_AA)
            cv2.circle(canvas, p1, 4, (245, 248, 255), -1, cv2.LINE_AA)

        # 5. Skull / Cranium contour & Ear-C7 CVA Reference Line
        if "skull" in skel.bones:
            sk = skel.bones["skull"]
            c_px = _to_px(intr.project(sk.position_m))
            edge_px = _to_px(intr.project(sk.position_m + np.array([sk.radius_m, 0.0, 0.0])))
            rad_px = int(np.clip(abs(edge_px[0] - c_px[0]), 12, 90))
            cv2.circle(canvas, c_px, rad_px, (215, 230, 245), 2, cv2.LINE_AA)

        # 6. Vertical Sagittal Plumb Line from S1 up to C1 height (makes SVA offset immediately visible!)
        if skel.vertebrae:
            p_s1 = skel.vertebrae[0].position_m
            p_c1 = skel.vertebrae[-1].position_m
            plumb_top = np.array([p_s1[0], p_c1[1] - 0.04, p_s1[2]], dtype=np.float64)
            pt_bot = _to_px(intr.project(p_s1))
            pt_top = _to_px(intr.project(plumb_top))
            # Draw crisp dashed emerald vertical plumb line
            steps = 16
            for k in range(0, steps, 2):
                a = k / steps
                b = min((k + 1) / steps, 1.0)
                q0 = (int(pt_bot[0] + a * (pt_top[0] - pt_bot[0])), int(pt_bot[1] + a * (pt_top[1] - pt_bot[1])))
                q1 = (int(pt_bot[0] + b * (pt_top[0] - pt_bot[0])), int(pt_bot[1] + b * (pt_top[1] - pt_bot[1])))
                cv2.line(canvas, q0, q1, (110, 225, 110), 1, cv2.LINE_AA)

        # 7. All 25 Oriented Vertebrae (S1 -> L5..L1 -> T12..T1 -> C7..C1)
        if skel.vertebrae:
            centers_3d = np.asarray([v.position_m for v in skel.vertebrae], dtype=np.float64)
            centers_2d = intr.project(centers_3d)
            cv2.polylines(canvas, [centers_2d.astype(np.int32)], False, (25, 35, 50), 6, cv2.LINE_AA)
            cv2.polylines(canvas, [centers_2d.astype(np.int32)], False, (240, 245, 255), 2, cv2.LINE_AA)

            for i, v in enumerate(skel.vertebrae):
                col = _REGION_BGR.get(v.region, (255, 255, 255))
                # Draw oriented transverse bar representing vertebral body width
                half_w = v.radius_m * 0.95
                r_axis = v.rotation_mat[:, 0]
                p_l = intr.project(v.position_m - half_w * r_axis)
                p_r = intr.project(v.position_m + half_w * r_axis)
                cv2.line(canvas, _to_px(p_l), _to_px(p_r), (15, 20, 32), 6, cv2.LINE_AA)
                cv2.line(canvas, _to_px(p_l), _to_px(p_r), col, 4, cv2.LINE_AA)

                # Posterior spinous process tick
                f_axis = v.rotation_mat[:, 2]
                p_sp = intr.project(v.position_m - v.radius_m * 1.15 * f_axis)
                cv2.line(canvas, _to_px(centers_2d[i]), _to_px(p_sp), (250, 250, 255), 2, cv2.LINE_AA)

                if show_vertebra_labels and v.name in ("S1", "L3", "T12", "T6", "C7", "C1"):
                    cx, cy = _to_px(centers_2d[i])
                    cv2.putText(
                        canvas, v.name, (cx + 12, cy + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (248, 250, 252), 1, cv2.LINE_AA,
                    )

        # Draw raw SpinePose explicit spine keypoints (if present) as gold diamonds for visual verification
        if output.filtered.spine_2d:
            for uv in output.filtered.spine_2d.values():
                px, py = _to_px(uv)
                cv2.drawMarker(canvas, (px, py), (0, 215, 255), cv2.MARKER_DIAMOND, 10, 2, cv2.LINE_AA)

    if show_hud:
        _draw_hud(canvas, output)

    return canvas


def _draw_hud(canvas: np.ndarray, output: PipelineOutput) -> None:
    panel_w, panel_h = 335, 265
    roi = canvas[14 : 14 + panel_h, 14 : 14 + panel_w].copy()
    bg = np.full_like(roi, (28, 18, 12))
    cv2.addWeighted(bg, 0.72, roi, 0.28, 0.0, roi)
    canvas[14 : 14 + panel_h, 14 : 14 + panel_w] = roi
    cv2.rectangle(canvas, (14, 14), (14 + panel_w, 14 + panel_h), (120, 90, 50), 1)

    m = output.metrics
    total_ms = output.timings_ms.get("total_ms", 0.0)
    fps = 1000.0 / max(total_ms, 0.1)

    y = 38
    cv2.putText(
        canvas,
        f"POSTURE PERFECT | {output.raw.estimator_name}",
        (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (248, 250, 252), 1, cv2.LINE_AA,
    )
    y += 24
    cv2.putText(
        canvas,
        f"FPS: {fps:4.1f}  (Est {output.timings_ms.get('estimate_ms', 0):.1f}ms | Sol {output.timings_ms.get('solve_ms', 0):.1f}ms)",
        (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (180, 215, 240), 1, cv2.LINE_AA,
    )
    y += 26

    if m.valid:
        score = m.posture_score or 0.0
        sc_col = (80, 230, 120) if score >= 80 else ((40, 195, 250) if score >= 60 else (70, 90, 250))
        cv2.putText(
            canvas, f"Posture Score: {score:.0f}/100",
            (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, sc_col, 2, cv2.LINE_AA,
        )
        y += 26
        rows = [
            f"CVA (Neck):    {m.cva_deg:5.1f} deg  (target >50)",
            f"Kyphosis T4-12:{m.thoracic_kyphosis_deg:+5.1f} deg  (20-40)",
            f"Lordosis L1-S1:{m.lumbar_lordosis_deg:+5.1f} deg  (40-60)",
            f"SVA Plumb:     {m.sva_cm:+5.1f} cm   (<4.0)",
            f"Pelvic Tilt:   {(m.pelvic_tilt_deg or 0.0):+5.1f} deg  (7-12)",
            f"Shoulder Tilt: {(m.shoulder_obliquity_deg or 0.0):+5.1f} deg  | Yaw {(m.facing_angle_deg or 0.0):+4.0f}",
        ]
        for line in rows:
            cv2.putText(
                canvas, line, (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (230, 238, 245), 1, cv2.LINE_AA
            )
            y += 20
        if m.flags:
            cv2.putText(
                canvas, "Flag: " + m.flags[0], (24, y + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.43, (95, 165, 255), 1, cv2.LINE_AA,
            )
    else:
        cv2.putText(
            canvas, "Waiting for person in camera view...",
            (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (140, 165, 190), 1, cv2.LINE_AA,
        )
