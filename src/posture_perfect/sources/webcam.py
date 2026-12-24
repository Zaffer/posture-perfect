from __future__ import annotations

import time
from collections.abc import Iterator

import cv2

from posture_perfect.core.registry import register_source
from posture_perfect.core.types import CameraIntrinsics, Frame
from posture_perfect.sources.base import FrameSource, apply_rotation_and_intrinsics


@register_source("webcam")
class WebcamSource(FrameSource):
    """Live V4L2 / OpenCV webcam capture tuned for low-latency high-FPS streaming (e.g., Logitech BRIO)."""

    def __init__(
        self,
        device: int | str = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        hfov_deg: float = 78.0,
        rotate_deg: int = 0,
        mirror: bool = False,
        max_frames: int | None = None,
    ) -> None:
        self.device = device
        self.width = width
        self.height = height
        self.fps = fps
        self.hfov_deg = hfov_deg
        self.rotate_deg = int(rotate_deg) % 360
        self.mirror = mirror
        self.max_frames = max_frames

        backend = cv2.CAP_V4L2 if isinstance(device, int) else cv2.CAP_ANY
        self._cap = cv2.VideoCapture(device, backend)
        if not self._cap.isOpened():
            self._cap = cv2.VideoCapture(device)
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open webcam device: {device}")

        # Request MJPEG first so USB cameras (like Logitech BRIO) unlock 720p/1080p @ 30-60 FPS
        self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap.set(cv2.CAP_PROP_FPS, fps)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or width
        actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or height
        self.intrinsics = CameraIntrinsics.from_fov(actual_w, actual_h, hfov_deg=hfov_deg)

    def frames(self) -> Iterator[Frame]:
        idx = 0
        t_start = time.perf_counter()
        while True:
            if self.max_frames is not None and idx >= self.max_frames:
                break
            ok, bgr = self._cap.read()
            if not ok or bgr is None:
                continue
            bgr, intr = apply_rotation_and_intrinsics(
                bgr, rotate_deg=self.rotate_deg, hfov_deg=self.hfov_deg, mirror=self.mirror
            )
            self.intrinsics = intr
            yield Frame(
                image_bgr=bgr,
                timestamp_s=time.perf_counter() - t_start,
                frame_idx=idx,
                intrinsics=intr,
            )
            idx += 1

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
