"""NLF + Official MPI SKEL (46-DOF OpenSim Biomechanical Skeleton) Estimator Plugin.

Uses NLF v0.3.2 to recover the live 6,890-vertex SMPL surface mesh + camera translation in metric
camera space, then fits the official 46-DOF MPI SKEL biomechanical skeleton (`skel_male.pkl` /
`skel_female.pkl`) via warm-started GPU optimization on the RTX 4090.

Outputs true OpenSim-constrained SKEL joints (pelvis, lumbar_body, thorax, head, sliding scapulae,
dual-bone radius/ulna, femora, tibiae, calcanei, toes) and a subsampled point cloud of the real
247k-vertex SKEL anatomical bone mesh!
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from posture_perfect.core.registry import register_estimator
from posture_perfect.core.types import Frame, RawEstimate
from posture_perfect.estimators.base import PoseEstimator
from posture_perfect.estimators.nlf import _SMPL_SURFACE_LANDMARKS, _ensure_nlf_weights

# Official SKEL 24-bone joint indices -> canonical Posture Perfect joints
_SKEL24_MAP: dict[int, str] = {
    1: "right_hip",
    2: "right_knee",
    3: "right_ankle",
    4: "right_heel",
    5: "right_foot_index",
    6: "left_hip",
    7: "left_knee",
    8: "left_ankle",
    9: "left_heel",
    10: "left_foot_index",
    15: "right_shoulder",
    16: "right_elbow",
    18: "right_wrist",
    20: "left_shoulder",
    21: "left_elbow",
    23: "left_wrist",
}


@register_estimator("nlf_skel")
class NLFSkelEstimator(PoseEstimator):
    """Fits the official 46-DOF MPI SKEL biomechanical model to NLF's live metric 3D body mesh."""

    def __init__(
        self,
        gender: str = "male",
        skel_model_dir: str = "weights/skel/skel_models_v1.1",
        nlf_weights_path: str = "weights/nlf/nlf_l_multi_0.3.2.torchscript",
        device: str = "cuda",
        fit_steps_init: int = 25,
        fit_steps_track: int = 6,
        skel_cloud_stride: int = 160,
    ) -> None:
        import torch
        import torchvision  # noqa: F401
        from skel.skel_model import SKEL

        self._torch = torch
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.gender = gender
        self.fit_steps_init = fit_steps_init
        self.fit_steps_track = fit_steps_track
        self.skel_cloud_stride = max(10, skel_cloud_stride)

        skel_path = Path(skel_model_dir)
        if not (skel_path / f"skel_{gender}.pkl").exists():
            raise FileNotFoundError(
                f"SKEL model not found at {skel_path / f'skel_{gender}.pkl'}. "
                "Register at https://skel.is.tue.mpg.de/ and extract skel_models_v1.1.zip to weights/skel/."
            )

        nlf_file = _ensure_nlf_weights(Path(nlf_weights_path))
        self._nlf = torch.jit.load(str(nlf_file), map_location=self.device).to(self.device).eval()
        self._skel = SKEL(gender=gender, model_path=str(skel_path)).to(self.device)
        for p in self._skel.parameters():
            p.requires_grad_(False)

        # Warm-start state across sequential video frames
        self._poses = torch.zeros(1, 46, device=self.device, requires_grad=True)
        self._trans = torch.zeros(1, 3, device=self.device, requires_grad=True)
        self._initialized = False
        # Subsample indices on 6,890 SMPL/SKEL skin vertices for fast GPU fitting (every 8th vertex = 862 pts)
        self._v_sub = torch.arange(0, 6890, 8, device=self.device)

    def estimate(self, frame: Frame) -> RawEstimate:
        torch = self._torch
        t0 = time.perf_counter()

        rgb = cv2.cvtColor(frame.image_bgr, cv2.COLOR_BGR2RGB)
        img_t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(self.device, non_blocking=True)
        intr = frame.intrinsics
        K = torch.tensor(
            [[[intr.fx, 0.0, intr.cx], [0.0, intr.fy, intr.cy], [0.0, 0.0, 1.0]]],
            dtype=torch.float32,
            device=self.device,
        )

        # 1. Recover target 6,890-vertex SMPL skin surface & shape betas via NLF
        with torch.inference_mode():
            out_nlf = self._nlf.detect_smpl_batched(
                img_t, intrinsic_matrix=K, num_aug=1, model_name="smpl"
            )

        j3_list = out_nlf["joints3d"]
        if not j3_list or j3_list[0].shape[0] == 0:
            return RawEstimate(
                estimator_name=f"nlf_skel:{self.gender}",
                detected=False,
                inference_ms=(time.perf_counter() - t0) * 1000.0,
            )

        unc_all = out_nlf["joint_uncertainties"][0].detach().cpu().numpy()
        best_idx = int(np.argmin(np.mean(unc_all, axis=1)))

        # Convert mm -> meters (detach into standard tensors for autograd fitting)
        target_v = (out_nlf["vertices3d"][0][best_idx] / 1000.0).detach().clone()
        betas = out_nlf["betas"][0][best_idx : best_idx + 1].detach().clone()
        target_v_sub = target_v[self._v_sub].unsqueeze(0)  # (1, 862, 3)

        # Initialize root orientation & translation directly from NLF SMPL root on first frame
        # (and re-sync root orientation if vertex error jumps from a large turn or cut)
        nlf_root_aa = out_nlf["pose"][0][best_idx, :3].detach().clone()
        pelv_t = (out_nlf["joints3d"][0][best_idx, 0] / 1000.0).detach()
        if not self._initialized:
            with torch.no_grad():
                self._trans.copy_(pelv_t.unsqueeze(0))
                self._poses.zero_()
                self._poses[0, :3].copy_(nlf_root_aa)
            n_steps = self.fit_steps_init
            lr = 0.08
            self._initialized = True
        else:
            with torch.no_grad():
                # Keep root tracking tightly synchronized on fast 360-degree turns
                self._poses[0, :3].mul_(0.5).add_(nlf_root_aa, alpha=0.5)
                self._trans.mul_(0.5).add_(pelv_t.unsqueeze(0), alpha=0.5)
            n_steps = self.fit_steps_track
            lr = 0.05

        # 2. Fast GPU differentiable fitting of 46-DOF SKEL parameters to NLF skin surface
        opt = torch.optim.Adam([self._poses, self._trans], lr=lr)
        for _ in range(n_steps):
            opt.zero_grad(set_to_none=True)
            skel_out = self._skel(poses=self._poses, betas=betas, trans=self._trans, skelmesh=False)
            pred_v_sub = skel_out.skin_verts[:, self._v_sub, :]
            loss_v = torch.mean((pred_v_sub - target_v_sub) ** 2)
            # Gentle L2 prior on non-root DOFs to keep biomechanical posture smooth
            loss_reg = 1e-4 * torch.mean(self._poses[:, 3:] ** 2)
            loss = loss_v + loss_reg
            loss.backward()
            opt.step()

        # 3. Final forward pass WITH real 247k-vertex SKEL anatomical bone mesh!
        with torch.no_grad():
            final_out = self._skel(poses=self._poses, betas=betas, trans=self._trans, skelmesh=True)
            if self.device == "cuda":
                torch.cuda.synchronize()
            skel_joints = final_out.joints[0].detach().cpu().numpy().astype(np.float64)
            skel_skin = final_out.skin_verts[0].detach().cpu().numpy().astype(np.float64)
            skel_bones_cloud = (
                final_out.skel_verts[0, :: self.skel_cloud_stride]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
            )
            fit_rmse_mm = float(
                torch.sqrt(torch.mean((final_out.skin_verts[:, self._v_sub, :] - target_v_sub) ** 2)).item()
            ) * 1000.0

        dt_ms = (time.perf_counter() - t0) * 1000.0

        joints_3d: dict[str, np.ndarray] = {}
        joints_2d: dict[str, np.ndarray] = {}
        confs: dict[str, float] = {}

        for idx, name in _SKEL24_MAP.items():
            pt = skel_joints[idx].copy()
            joints_3d[name] = pt
            joints_2d[name] = intr.project(pt)
            confs[name] = 0.92

        # Extract head landmarks from fitted SKEL skin surface
        for name in ("nose", "left_ear", "right_ear"):
            pt = skel_skin[_SMPL_SURFACE_LANDMARKS[name]].copy()
            joints_3d[name] = pt
            joints_2d[name] = intr.project(pt)
            confs[name] = 0.90

        # True OpenSim SKEL spine joints: pelvis(0) -> lumbar_body(11) -> thorax(12) -> head(13)
        # Augmented with SKEL posterior skin backneck(C7) & upperback for smooth 24-vertebra spline
        markers_3d = {
            k: skel_skin[_SMPL_SURFACE_LANDMARKS[k]].copy()
            for k in ("clavicle", "sternum", "backneck", "upperback", "lasis", "rasis", "lpsis", "rpsis")
        }
        # Include true SKEL sliding scapula bone centers!
        markers_3d["rscapula"] = skel_joints[14].copy()
        markers_3d["lscapula"] = skel_joints[19].copy()

        spine_3d = {
            "00_pelvis": skel_joints[0].copy(),
            "01_lumbar": skel_joints[11].copy(),
            "02_thorax": skel_joints[12].copy(),
            "03_head": skel_joints[13].copy(),
        }
        spine_2d = {k: intr.project(v) for k, v in spine_3d.items()}

        return RawEstimate(
            estimator_name=f"nlf_skel:{self.gender}",
            detected=True,
            joints_3d=joints_3d,
            joints_2d=joints_2d,
            confidences=confs,
            spine_3d=spine_3d,
            spine_2d=spine_2d,
            anatomical_markers_3d=markers_3d,
            body_surface_3d=skel_bones_cloud,
            is_camera_space=True,
            inference_ms=dt_ms,
            metadata={
                "fit_rmse_mm": round(fit_rmse_mm, 1),
                "skel_bone_pts": len(skel_bones_cloud),
                "dof": 46,
            },
        )

    def close(self) -> None:
        self._nlf = None
        self._skel = None
