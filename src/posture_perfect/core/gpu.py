"""GPU / CUDA runtime helpers for ONNX Runtime & PyTorch acceleration."""

from __future__ import annotations

_PRELOADED = False


def ensure_onnx_cuda_preloaded() -> None:
    """Preload pip-installed NVIDIA CUDA/cuDNN/cuRAND libraries for onnxruntime-gpu."""
    global _PRELOADED
    if _PRELOADED:
        return
    _PRELOADED = True
    try:
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls(cuda=True, cudnn=True)
    except Exception:
        pass
