#!/usr/bin/env python3
"""Export Posture Perfect's SOTA clinical models to browser-ready WebGPU/WASM FP16 ONNX.

Exports:
  1. nlf_l_clinical_117_fp16.onnx (~236 MB):
     NeurIPS 2024 Neural Localizer Fields (NLF-L v0.3.2) baked with all 117 clinical markers
     (87 BML-MoVi optical mocap markers: ASIS/PSIS pelvis, sternum, clavicle, backneck/C7,
     upperback, scapulae, ribcage, 4-point cranium + 30 SMPL+head internal joints).
     Outputs exact crop pixel coords (coords2d_px), metric 3D coords (coords3d_m), and
     per-marker uncertainties directly.
  2. spinepose_l_fp16.onnx (~57 MB):
     DFKI SpinePose 2.1 Large (SpineTrack-37 with 9 explicit vertebral chain landmarks).
  3. spinepose_lifter_fp16.onnx (~4.7 MB):
     DFKI SpinePose 2.1 2D->3D neural pose lifter.
  4. nlf_l_clinical_117_meta.json:
     Exact marker names, indices, and anatomical mapping consumed by the TypeScript engine.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
import torch
import torchvision  # noqa: F401 - required before torch.jit.load


class NLFClinicalONNX(torch.nn.Module):
    """Static-graph wrapper around NLF-L backbone + baked 117-marker LocalizerHead."""

    def __init__(self, crop_model: torch.nn.Module, w_tensor: torch.Tensor, b_tensor: torch.Tensor) -> None:
        super().__init__()
        self.backbone = crop_model.backbone
        self.head_layer = crop_model.heatmap_head.layer
        self.depth = int(crop_model.heatmap_head.depth)
        self.proc_side = float(crop_model.heatmap_head.proc_side)
        self.stride_test = float(crop_model.heatmap_head.stride_test)
        self.box_size_m = float(crop_model.heatmap_head.box_size_m)
        self.uncert_bias = float(crop_model.heatmap_head.uncert_bias)
        self.uncert_bias2 = float(crop_model.heatmap_head.uncert_bias2)
        self.uncert_scale = 1.0 if bool(crop_model.heatmap_head.fix_uncert_factor) else 3.0

        w_conv = w_tensor.flatten(0, 1).unsqueeze(-1).unsqueeze(-1).float().contiguous()
        b_conv = b_tensor.reshape(-1).float().contiguous()
        self.register_buffer("w_conv", w_conv)
        self.register_buffer("b_conv", b_conv)
        self.n_points = int(w_tensor.shape[0])
        self.n_out_ch = 2 + self.depth  # 10

        # Exact affine constants from NLF heatmap_to_image & heatmap_to_metric (centered_stride=True)
        # For proc_side=384, stride_test=32 (12x12 grid), box_size_m=2.2:
        #   coords2d_px = c2_raw * (384 - 32) + 16
        #   coords3d_xy = c3_raw * (2.2 * 11 / 12) + (2.2 / 24)
        #   coords3d_z  = c3_raw * 2.2
        self.px_scale = self.proc_side - self.stride_test
        self.px_offset = self.stride_test * 0.5
        grid_side = self.proc_side / self.stride_test  # 12.0
        self.met_xy_scale = self.box_size_m * (grid_side - 1.0) / grid_side
        self.met_xy_offset = self.box_size_m / (2.0 * grid_side)

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Input image: (1, 3, 384, 384) linear-RGB float32 in [0, 1]
        feats = self.head_layer(self.backbone(image))
        logits = torch.nn.functional.conv2d(feats, self.w_conv, self.b_conv)
        N, _, H, W = logits.shape
        logits = logits.reshape(N, self.n_points, self.n_out_ch, H, W)

        uncert_map = logits[:, :, 0, :, :]
        metric_logits = logits[:, :, 1, :, :]
        hm3d_logits = logits[:, :, 2:, :, :]

        # 2D soft-argmax for metric X, Y
        m_prob = torch.softmax(metric_logits.reshape(N, self.n_points, H * W), dim=-1).reshape(N, self.n_points, H, W)
        ys = torch.linspace(0.0, 1.0, H, device=image.device, dtype=image.dtype).reshape(1, 1, H, 1)
        xs = torch.linspace(0.0, 1.0, W, device=image.device, dtype=image.dtype).reshape(1, 1, 1, W)
        metric_x = torch.sum(m_prob * xs, dim=(2, 3)) * self.met_xy_scale + self.met_xy_offset
        metric_y = torch.sum(m_prob * ys, dim=(2, 3)) * self.met_xy_scale + self.met_xy_offset

        # 3D softmax over (D, H, W)
        D = self.depth
        hm3d_prob = torch.softmax(hm3d_logits.reshape(N, self.n_points, D * H * W), dim=-1).reshape(
            N, self.n_points, D, H, W
        )
        hm2d = torch.sum(hm3d_prob, dim=2)

        # Per-marker uncertainty
        unc = torch.sum(uncert_map * hm2d, dim=(2, 3))
        unc = (torch.nn.functional.softplus(unc + self.uncert_bias) + self.uncert_bias2) * self.uncert_scale

        # Crop 2D pixel coords & metric relative Z
        zs = torch.linspace(0.0, 1.0, D, device=image.device, dtype=image.dtype).reshape(1, 1, D, 1, 1)
        c2d_x = torch.sum(hm2d * xs, dim=(2, 3)) * self.px_scale + self.px_offset
        c2d_y = torch.sum(hm2d * ys, dim=(2, 3)) * self.px_scale + self.px_offset
        c3d_z = torch.sum(hm3d_prob * zs, dim=(2, 3, 4)) * self.box_size_m

        coords2d_px = torch.stack([c2d_x, c2d_y], dim=-1)
        coords3d_m = torch.stack([metric_x, metric_y, c3d_z], dim=-1)
        return coords2d_px, coords3d_m, unc


def convert_to_fp16(src_path: Path, dst_path: Path, min_elems: int = 128) -> None:
    """Universal WebGPU + WASM compatible W16A32 compression:
    Stores all large FP32 weight initializers (>= min_elems) as FP16 (cutting model download
    size by 50%) and inserts an ONNX Cast(FLOAT16 -> FLOAT) node right before each weight's
    consumers. Every compute op (Conv, Mul, Div, Sigmoid, Add, Softmax, etc.) executes in
    standard FP32, guaranteeing 100% compatibility across WebGPU (with or without shader-f16)
    and WASM SIMD CPU with zero missing-kernel errors.
    """
    model = onnx.load(str(src_path))
    graph = model.graph

    cast_nodes: list[onnx.NodeProto] = []
    converted_names: dict[str, str] = {}

    for init in graph.initializer:
        if init.data_type != TensorProto.FLOAT:
            continue
        arr = numpy_helper.to_array(init)
        if arr.size < min_elems:
            continue
        # Clamp safely within finite FP16 range before casting
        arr_f16 = np.clip(arr, -65504.0, 65504.0).astype(np.float16)
        f16_name = f"{init.name}__w16"
        orig_name = init.name
        converted_names[orig_name] = f16_name

        # Replace initializer payload in-place with FP16 tensor under f16_name
        new_init = numpy_helper.from_array(arr_f16, name=f16_name)
        init.CopyFrom(new_init)

        # Insert Cast(f16_name -> orig_name, to=FLOAT) at top of graph
        cast_nodes.append(
            helper.make_node(
                "Cast",
                inputs=[f16_name],
                outputs=[orig_name],
                name=f"Cast_w16_{len(cast_nodes)}",
                to=TensorProto.FLOAT,
            )
        )

    # Prepend all Cast nodes so every original consumer receives FP32 seamlessly
    if cast_nodes:
        existing_nodes = list(graph.node)
        del graph.node[:]
        graph.node.extend(cast_nodes)
        graph.node.extend(existing_nodes)

    onnx.save(model, str(dst_path))


def export_nlf(weights_path: Path, out_dir: Path, keep_fp32: bool = False) -> None:
    print(f"\n[1/3] Loading NLF TorchScript from {weights_path} ...")
    t0 = time.perf_counter()
    m = torch.jit.load(str(weights_path), map_location="cpu").float().eval()

    bml_idx = m.per_skeleton_indices["bml_movi_87"].detach().clone().long()
    smpl_idx = m.per_skeleton_indices["smpl+head_30"].detach().clone().long()
    bml_names = list(m.per_skeleton_joint_names["bml_movi_87"])
    smpl_names = list(m.per_skeleton_joint_names["smpl+head_30"])
    all_names = bml_names + smpl_names

    canon_all = torch.cat(
        [m.crop_model.canonical_locs_init[bml_idx], m.crop_model.canonical_locs_init[smpl_idx]],
        dim=0,
    )
    with torch.inference_mode():
        w_dict = m.crop_model.get_weights_for_canonical_points(canon_all)

    wrapper = NLFClinicalONNX(m.crop_model, w_dict["w_tensor"], w_dict["b_tensor"]).eval()
    dummy = torch.rand(1, 3, 384, 384, dtype=torch.float32)

    fp32_path = out_dir / "nlf_l_clinical_117_fp32.onnx"
    fp16_path = out_dir / "nlf_l_clinical_117_fp16.onnx"

    print(f"  Exporting static 117-marker ONNX graph -> {fp32_path} ...")
    scripted = torch.jit.script(wrapper)
    torch.onnx.export(
        scripted,
        (dummy,),
        str(fp32_path),
        input_names=["image"],
        output_names=["coords2d_px", "coords3d_m", "uncertainties"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    print(f"  Converting to universal WebGPU/WASM W16A32 FP16-weight ONNX -> {fp16_path} ...")
    convert_to_fp16(fp32_path, fp16_path)

    # Verify parity between PyTorch FP32 and ONNX FP16
    with torch.inference_mode():
        ref_2d, ref_3d, ref_u = wrapper(dummy)
    sess = ort.InferenceSession(str(fp16_path), providers=["CPUExecutionProvider"])
    o2, o3, ou = sess.run(None, {"image": dummy.numpy()})
    err_2d = float(np.abs(o2 - ref_2d.numpy()).max())
    err_3d_mm = float(np.abs(o3 - ref_3d.numpy()).max() * 1000.0)
    err_u = float(np.abs(ou - ref_u.numpy()).max())
    print(
        f"  Verified NLF-L FP16 ({fp16_path.stat().st_size / 1e6:.1f} MB) in {time.perf_counter() - t0:.1f}s | "
        f"max err: 2D={err_2d:.3f} px, 3D={err_3d_mm:.3f} mm, uncert={err_u:.4f}"
    )

    # Save exact marker metadata JSON (committed to git for TS engine!)
    meta = {
        "model": "nlf_l_clinical_117_fp16",
        "input_resolution": 384,
        "box_size_m": float(m.crop_model.heatmap_head.box_size_m),
        "n_bml": len(bml_names),
        "n_smpl": len(smpl_names),
        "bml_names": bml_names,
        "smpl_names": smpl_names,
        "all_names": all_names,
    }
    meta_path = out_dir / "nlf_l_clinical_117_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"  Wrote metadata -> {meta_path}")

    if not keep_fp32:
        fp32_path.unlink(missing_ok=True)


def export_spinepose(cache_dir: Path, out_dir: Path) -> None:
    sp_src = cache_dir / "spinepose-l_32xb256-10e_simspine-256x192.onnx"
    lift_src = cache_dir / "spinepose_lifter_8xb256-90e_simspine-37x2.onnx"

    if sp_src.exists():
        print(f"\n[2/3] Converting SpinePose-L -> universal W16A32 FP16-weight ONNX ...")
        t0 = time.perf_counter()
        sp_dst = out_dir / "spinepose_l_fp16.onnx"
        convert_to_fp16(sp_src, sp_dst)
        # Verify numeric parity
        dummy = np.random.randn(1, 3, 256, 192).astype(np.float32)
        s_ref = ort.InferenceSession(str(sp_src), providers=["CPUExecutionProvider"])
        s_f16 = ort.InferenceSession(str(sp_dst), providers=["CPUExecutionProvider"])
        r_x, r_y = s_ref.run(None, {"input": dummy})
        f_x, f_y = s_f16.run(None, {"input": dummy})
        px_err = float(
            max(
                np.abs(np.argmax(r_x, axis=-1) - np.argmax(f_x, axis=-1)).max(),
                np.abs(np.argmax(r_y, axis=-1) - np.argmax(f_y, axis=-1)).max(),
            )
            / 2.0
        )
        print(
            f"  Verified SpinePose-L FP16 ({sp_dst.stat().st_size / 1e6:.1f} MB) in {time.perf_counter() - t0:.1f}s | "
            f"max SimCC argmax diff: {px_err:.2f} px"
        )
    else:
        print(f"  WARNING: {sp_src} not found in cache; skipping SpinePose-L.")

    if lift_src.exists():
        print(f"\n[3/3] Converting SpinePose 3D Lifter -> universal W16A32 FP16-weight ONNX ...")
        t0 = time.perf_counter()
        lift_dst = out_dir / "spinepose_lifter_fp16.onnx"
        convert_to_fp16(lift_src, lift_dst)
        dummy2d = np.random.randn(1, 37, 2).astype(np.float32) * 0.25
        s_ref = ort.InferenceSession(str(lift_src), providers=["CPUExecutionProvider"])
        s_f16 = ort.InferenceSession(str(lift_dst), providers=["CPUExecutionProvider"])
        r_3d = s_ref.run(None, {"x2d": dummy2d})[0]
        f_3d = s_f16.run(None, {"x2d": dummy2d})[0]
        err_3d = float(np.abs(r_3d - f_3d).max())
        print(
            f"  Verified SpinePose Lifter FP16 ({lift_dst.stat().st_size / 1e6:.1f} MB) in {time.perf_counter() - t0:.1f}s | "
            f"max 3D diff: {err_3d:.5f}"
        )
    else:
        print(f"  WARNING: {lift_src} not found in cache; skipping SpinePose Lifter.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Posture Perfect SOTA models to WebGPU FP16 ONNX")
    parser.add_argument(
        "--nlf-weights",
        type=Path,
        default=Path("weights/nlf/nlf_l_multi_0.3.2.torchscript"),
    )
    parser.add_argument(
        "--spinepose-cache",
        type=Path,
        default=Path.home() / ".cache/spinepose/hub/checkpoints",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("web/public/models"),
    )
    parser.add_argument("--keep-fp32", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    export_nlf(args.nlf_weights, args.out_dir, keep_fp32=args.keep_fp32)
    export_spinepose(args.spinepose_cache, args.out_dir)
    print("\nDone! Exported browser clinical models:")
    for p in sorted(args.out_dir.iterdir()):
        print(f"  {p.name:36s}  {p.stat().st_size / 1e6:6.2f} MB")


if __name__ == "__main__":
    main()
